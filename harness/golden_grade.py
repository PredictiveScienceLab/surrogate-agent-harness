"""Host-side golden grading (phase 6).

Grades a finished capsule's preserved deliverable (workspace/bench/workspace/
model.py + weights) against the case's GOLDEN test set, OUTSIDE the capsule:
the golden arrays are excluded from the capsule snapshot and the in-capsule
evaluator only ever saw the agent's own arrays (a self-check with no gate
authority). See notes/190-phase6-design.md §2.4.

Mechanics: a symlink staging dir (everything in the deliverable except
X_test/Y_test), golden arrays linked in, evaluation/evaluate.py run unchanged
with the capsule's own venv when present (agents' deps live there). The
golden manifest's sha256 is verified first; a mismatch REFUSES to grade.
Result is written back as the run's authoritative grade: benchmark_summary.json
gets evaluation/passed from the golden grade, and the in-capsule self-check is
preserved under evaluation_selfcheck / passed_selfcheck.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
GOLDEN_FILES = ("X_test.npy", "Y_test.npy")
# One host-side evaluator at a time. Arms are launched as separate study_run
# processes and each grades its own experiment at batch end; on a large-field
# case (kh: X_test 8.4 GB, Y_test 9.2 GB, predict() over all n at once) a single
# evaluator needs tens of GB, and three concurrent ones exhausted the 64 GB study
# machine on 2026-09-11 (4/9 kh grades died with no results file). Serialize.
LOCK_PATH = Path(os.environ.get("GOLDEN_GRADE_LOCK", str(REPO / ".iar" / "golden_grade.lock")))


@contextlib.contextmanager
def grading_lock(path: Path | None = None):
    path = Path(path) if path is not None else LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def golden_dir(case: str) -> Path:
    return REPO / "cases" / case / "workspace"


def has_golden(case: str) -> bool:
    g = golden_dir(case)
    return (g / "golden_manifest.json").exists() and all((g / f).exists() for f in GOLDEN_FILES)


def sequester_excludes(case: str) -> list[str]:
    """Snapshot excludes so the golden set never enters a capsule. Applies only
    to cases that carry a golden_manifest.json. Since the 2026-11-21 repair that includes the
    real-data cases (concrete, autoinjector): their test split is sequestered too, and each
    case's capsule_excludes.txt removes the copies an agent could otherwise reach."""
    if not has_golden(case):
        return []
    base = f"cases/{case}/workspace"
    return [f"{base}/X_test.npy", f"{base}/Y_test.npy", f"{base}/golden_manifest.json",
            f"{base}/gen_golden_testset.py", f"{base}/gen_dof_maps.py",
            f"{base}/golden_*_order", f"{base}/mesh_coords.npy",
            f"{base}/dof_to_vertex_map.npy", f"{base}/vertex_to_dof_map.npy"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 26), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_golden(case: str) -> dict[str, Any]:
    """Raise if the golden arrays do not match their manifest — never grade on
    tampered or stale arrays."""
    g = golden_dir(case)
    man = json.loads((g / "golden_manifest.json").read_text())
    want = man.get("sha256") or man.get("sha256_file") or {}
    import numpy as np
    for f in GOLDEN_FILES:
        key = f.replace(".npy", "")
        expect = want.get(key) or want.get(f)
        if not expect:
            raise RuntimeError(f"golden manifest for {case} has no sha256 for {f}")
        a = np.load(g / f, mmap_mode="r")
        got = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        if got != expect and _sha256(g / f) != expect:
            raise RuntimeError(f"GOLDEN HASH MISMATCH for {case}/{f}: refusing to grade")
    return man


def stage(bench_ws: Path, golden_ws: Path, staging: Path) -> Path:
    ws = staging / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    for item in bench_ws.iterdir():
        if item.name in (*GOLDEN_FILES, "results.json", "__pycache__"):
            continue
        dst = ws / item.name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(item.resolve())
    for name in GOLDEN_FILES:
        dst = ws / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        _private_copy((golden_ws / name).resolve(), dst)
    return ws


def _private_copy(src: Path, dst: Path) -> None:
    """Give the graded code its OWN copy of a golden array, never a link to it. The evaluator can run the agent's
    reproduce.py in the staged directory, and a brief allows that script to write X_test.npy / Y_test.npy; through a
    symlink that write landed in the sequestered set itself (2026-11-22, p7-smoke3-autoinjector-bare overwrote the
    Autoinjector golden arrays). On APFS `cp -c` is a copy-on-write clone: no time or space even for the 8 GB sets."""
    if sys.platform == "darwin":
        if subprocess.call(["/bin/cp", "-c", str(src), str(dst)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
            return
        if dst.exists():
            dst.unlink()
    import shutil
    shutil.copyfile(src, dst)


def capsule_python(capsule: Path) -> str:
    """Interpreter to grade `capsule` with: its own venv (the agent's installed
    deps and versions). A capsule whose venv was removed for disk space carries
    `env_freeze.txt`; grading that one with another environment could crash or
    change the number without saying so, so it is an error until the venv is
    rebuilt (harness/rebuild_capsule_env.py). A capsule with neither (unit tests,
    pre-capsule-venv runs) falls back to this interpreter, as before."""
    capsule = Path(capsule)
    cap_py = capsule / "env" / ".venv" / "bin" / "python"
    if cap_py.exists():
        return str(cap_py)
    if (capsule / "env_freeze.txt").exists():
        raise RuntimeError(
            f"{capsule}: env/.venv was removed (env_freeze.txt present). Rebuild it first:\n"
            f"  python harness/rebuild_capsule_env.py {capsule}")
    return sys.executable


def grade_capsule(capsule: Path, case: str, *, timeout: int = 3600) -> dict[str, Any]:
    """Grade one capsule host-side; returns the golden results dict and updates
    benchmark_summary.json in place (self-check preserved)."""
    capsule = Path(capsule).resolve()   # callers may pass relative paths; the evaluator runs from a staged cwd
    bench = capsule / "workspace" / "bench"
    bench_ws = bench / "workspace"
    summ_path = bench / "benchmark_summary.json"
    if not (bench_ws / "model.py").exists():
        res = {"passed": False, "error": "no model.py delivered", "deliverable_ok": False}
    else:
        py = capsule_python(capsule)   # raises for a stripped capsule, before anything is written
        man = verify_golden(case)
        staging = capsule / "golden_grade"
        stage(bench_ws, golden_dir(case), staging)
        res_path = staging / "results_golden.json"
        cmd = [py, str(REPO / "evaluation" / "evaluate.py"), "--workspace", str(staging),
               "--config", str(REPO / "cases" / case / "expected.yaml"), "--output", str(res_path)]
        try:
            with grading_lock():
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=staging / "workspace")
            (staging / "evaluator.stderr.log").write_text(proc.stderr or "")
            (staging / "evaluator.stdout.log").write_text(proc.stdout or "")
            if proc.returncode != 0 and not res_path.exists():
                tail = "\n".join((proc.stderr or "").strip().splitlines()[-8:])
                raise RuntimeError(f"evaluator exited {proc.returncode} without a results file; stderr tail:\n{tail}")
            res = json.loads(res_path.read_text())
            verify_golden(case)   # the sequestered set must be untouched by what was just graded
        except Exception as e:  # noqa: BLE001 — record, never kill a batch
            res = {"passed": False, "error": f"golden grade failed: {type(e).__name__}: {e}"}
        res["golden_sha256"] = man.get("sha256") or man.get("sha256_file")
        res["grader"] = "host-side golden (phase 6)"
    if summ_path.exists():
        summ = json.loads(summ_path.read_text())
        if "evaluation_selfcheck" not in summ:
            summ["evaluation_selfcheck"] = summ.get("evaluation")
            summ["passed_selfcheck"] = summ.get("passed")
        summ["evaluation"] = res
        summ["passed"] = bool(res.get("passed"))
        summ["golden_graded"] = True
        summ_path.write_text(json.dumps(summ, indent=2))
    return res


def grade_experiment(experiment_dir: Path, case: str) -> list[dict[str, Any]]:
    out = []
    for cap in sorted(experiment_dir.glob("capsules/run-*")):
        res = grade_capsule(cap, case)
        metric = next((v for k, v in res.items() if ("nrmse" in k.lower() or k == "test_mape") and isinstance(v, (int, float))), None)
        print(f"[golden] {experiment_dir.name}/{cap.name}: passed={res.get('passed')} metric={metric}"
              + (f" error={res.get('error')}" if res.get("error") else ""), flush=True)
        out.append({"run_id": cap.name, **res})
    return out
