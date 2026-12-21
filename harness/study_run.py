#!/usr/bin/env python3
"""Study runner: assemble + launch one iar experiment for a (case, arm) cell.

The onion (see notes/110-statistical-analysis-plan.md):

    iar  (outer: isolation / fairness / replicability)
      -> harness/harness.py  (middle: prompt assembly + hard-gate validation)
        -> agent  (inner: builds the surrogate)

This script computes the arm's capsule excludes (harness/arm_prompts.py), builds
the `iar run` invocation with harness as the --agent-command, and either prints
it (--dry-run) or executes it. Capability is enforced by construction: iar
snapshots the repo MINUS this arm's excluded skill dirs, so the agent only has
the toolkit its arm allows.

Examples:
    # print the assembled command (no capsule created):
    python harness/study_run.py --case branin-surrogate --arm full --dry-run
    # launch a 1-run smoke of the bare arm on friedman1:
    python harness/study_run.py --case friedman1-surrogate --arm bare --runs 1
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from harness.arm_prompts import (ARMS, ARM_LABELS, arm_capsule_excludes,
                               arm_registered_skills)
from harness.harness import resolve_session_limit

IAR = Path(__file__).resolve().parent / "capsule" / "isolated_agent_runs.py"
CREDS = Path.home() / ".claude" / ".credentials.json"
FOUNDRY_SETTINGS = Path.home() / ".claude" / "settings.iar-foundry.json"
HOST_SETTINGS = Path.home() / ".claude" / "settings.json"
KEYCHAIN_SERVICE = "Claude Code-credentials"


def _foundry_mode() -> bool:
    return os.environ.get("IAR_USE_FOUNDRY", "").strip().lower() in ("1", "true", "yes", "on")


def _foundry_configured() -> bool:
    """True iff the Foundry override file has a non-empty API token to fall back on."""
    try:
        d = json.loads(FOUNDRY_SETTINGS.read_text())
        return bool(d.get("env", {}).get("ANTHROPIC_AUTH_TOKEN"))
    except Exception:
        return False


def _subscription_token_remaining_s():
    """Seconds until the subscription OAuth access token expires, or None if unknown.

    Reads the live Keychain on macOS (the session keeps it fresh), else the exported
    file. Used by the `auto` auth policy to decide whether a cell would outlive the
    ~8h subscription token and hit a mid-run login death.
    """
    raw = None
    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
                capture_output=True, text=True, timeout=15)
            if r.returncode == 0:
                raw = r.stdout.strip()
        except Exception:
            raw = None
    if not raw and CREDS.exists():
        try:
            raw = CREDS.read_text()
        except Exception:
            raw = None
    if not raw:
        return None
    try:
        o = json.loads(raw)
        o = o.get("claudeAiOauth", o)
        exp = o.get("expiresAt") or o.get("expires_at")
        return (exp / 1000.0 - time.time()) if exp else None
    except Exception:
        return None


def resolve_auth(mode: str, runs: int, timeout: int, *, verbose: bool = True) -> bool:
    """Pick the auth backend and set IAR_USE_FOUNDRY to match. Returns True for Foundry.

    `timeout` must be a resolved NUMERIC seconds value (never None) — when --timeout
    was left unset by the caller, resolve it first via
    `harness.harness.resolve_session_limit(case_dir, None)` (the case's budget.yaml
    session.max_seconds, else 3600) so this estimate matches what the harness will
    actually enforce.

    Policy (subscription is the default; Foundry only when needed):
      * an explicit env `IAR_USE_FOUNDRY=1` still forces Foundry (back-compat);
      * `--auth foundry` forces the API-key path (falls back to subscription with a
        warning if no Foundry token is configured);
      * `--auth subscription` forces the OAuth path;
      * `--auth auto` (default) uses subscription UNLESS the token would likely expire
        during this cell — worst-case need = runs × min(timeout, 900s) + 10min margin —
        in which case it switches to Foundry to avoid a mid-run login death. Long
        multi-cell BATCHES should pass `--auth foundry` explicitly.
    """
    if _foundry_mode():          # explicit env request wins
        mode = "foundry"
    use = False
    if mode == "foundry":
        if _foundry_configured():
            use = True
        else:
            print("[auth] --auth foundry requested but no token in "
                  f"{FOUNDRY_SETTINGS.name}; using subscription instead", file=sys.stderr)
    elif mode == "auto":
        rem = _subscription_token_remaining_s()
        # Worst case = the full per-run session budget. The old `min(timeout, 900)`
        # cap assumed real runs end within ~15 min; with 6-8 h sessions sanctioned
        # by budget.yaml it understated need and picked a token that dies mid-cell
        # (removed 2026-08-05).
        need = runs * int(timeout) + 600
        if rem is not None and rem < need:
            if _foundry_configured():
                use = True
                if verbose:
                    print(f"[auth] auto → FOUNDRY: subscription token expires in {rem/60:.0f} min, "
                          f"cell may need up to {need/60:.0f} min")
            else:
                # No fallback exists: proceeding would burn the cell to a mid-run
                # login death. STOP like the other launch guards.
                hint = ("a fresh /login (~8h token) covers it"
                        if need <= 470 * 60 else
                        "even a fresh token cannot cover it — configure Foundry or split the batch")
                print(f"[auth] STOP: subscription token has {rem/60:.0f} min left, but this "
                      f"cell may need up to {need/60:.0f} min and no Foundry token is configured "
                      f"({FOUNDRY_SETTINGS.name}); {hint}.", file=sys.stderr)
                sys.exit(2)
        elif verbose:
            tok = f"{rem/60:.0f} min left" if rem is not None else "lifetime unknown"
            print(f"[auth] auto → subscription ({tok})")
    os.environ["IAR_USE_FOUNDRY"] = "1" if use else "0"
    if verbose:
        print(f"[auth] backend: {'FOUNDRY (API key, no 8h wall)' if use else 'subscription (OAuth)'}")
    return use


def _slug(raw: str) -> str:
    """iar requires lowercase/hyphen-safe experiment ids — sanitize to avoid a
    late exit-2 (mirrors iar's own slugify)."""
    s = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:80] or "exp"



def require_effort(required: str, *, verbose: bool = True) -> str:
    """Assert the capsule will run at the REQUIRED reasoning effort, or abort.

    `effortLevel` is not something our tooling sets — iar hands the capsule a
    settings.json and whatever that file says becomes the run's effort. Which file
    depends on the auth backend: subscription copies the host ~/.claude/settings.json,
    while IAR_USE_FOUNDRY swaps in settings.iar-foundry.json. Those two disagreed
    (high vs medium), which is how Phase-2 ended up 120 high / 72 medium with nothing
    in the results showing it.

    Recording it (runs.csv `effort_level`) only detects drift AFTER the compute is
    spent. This check refuses to start, so a mis-set knob costs seconds, not hours.
    Returns the effort that will actually be used.
    """
    src = FOUNDRY_SETTINGS if _foundry_mode() else HOST_SETTINGS
    try:
        effort = json.loads(src.read_text()).get("effortLevel")
    except Exception as e:
        print(f"[effort] ABORT: cannot read {src} ({e}). Effort would be unverifiable.",
              file=sys.stderr)
        raise SystemExit(2)
    if effort != required:
        print(f"[effort] ABORT: {src.name} has effortLevel={effort!r}, study requires "
              f"{required!r}.\n"
              f"         Every run in this study is {required} effort; a mismatch is a "
              f"silent confound.\n"
              f"         Fix the setting (or pass --effort {effort} to deliberately "
              f"run a different tier).", file=sys.stderr)
        raise SystemExit(2)
    if verbose:
        print(f"[effort] {effort} (from {src.name})")
    return effort


def refresh_subscription_credentials(verbose: bool = True) -> None:
    """Re-export the Claude subscription OAuth token from the macOS Keychain to
    ~/.claude/.credentials.json — the file the iar capsule copies in for auth.

    The interactive session keeps the Keychain token fresh (it refreshes on
    expiry); the exported file goes stale, so we re-export right before each
    launch to remove that friction. Best-effort: skipped under IAR_USE_FOUNDRY
    (Foundry path) and off macOS; a failure warns but does not abort — the
    existing file (and the capsule's own refresh via the copied refreshToken)
    may still carry the run.
    """
    if _foundry_mode() or sys.platform != "darwin":
        return
    try:
        res = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
            capture_output=True, text=True, timeout=15,
        )
        raw = res.stdout.strip()
        if res.returncode != 0 or not raw:
            if verbose:
                print(f"[cred] warning: could not read Keychain '{KEYCHAIN_SERVICE}' "
                      f"({res.stderr.strip()[:120]}); using existing {CREDS.name} if present",
                      file=sys.stderr)
            return
        json.loads(raw)  # validate it is the expected credential JSON before writing
        CREDS.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: temp + rename, so concurrent study_run processes never
        # expose a truncated .credentials.json to an in-flight capsule copy.
        tmp = CREDS.with_name(f".credentials.json.tmp-{os.getpid()}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(raw + "\n")
        os.replace(tmp, CREDS)
        if verbose:
            print(f"[cred] refreshed subscription token -> {CREDS}")
    except Exception as e:  # noqa: BLE001 — never block a run on the refresh
        if verbose:
            print(f"[cred] warning: credential refresh skipped ({e}); using existing creds",
                  file=sys.stderr)

# Snapshot noise never worth copying into a capsule. NOTE: we deliberately do
# NOT exclude *.npy globally — several cases ship .npy test data the agent needs;
# instead we exclude all NON-TARGET cases per run (build_iar_command), so a
# friedman1 capsule never drags in kelvin-helmholtz's ~8GB of tensors.
STD_EXCLUDES = [".iar", "venv", ".git", "__pycache__", "*.pyc",
                "archive", ".claude", "node_modules", "notes", "analysis", "results", "environment",
                "README.md", "AGENTS.md", "CITATION.cff",
                # paper_runs/ holds prior runs' DELIVERABLES (incl. other arms' model.py for
                # the SAME case) — snapshotting it would let an agent read/copy the answer.
                # Study-contamination + ~99MB/capsule. Never put it in a capsule.
                # glob: paper_runs_phase3b/_phase3pde/_phase4_cheap etc. must ALL stay
                # out — the bare name stopped matching once suffixed archives appeared,
                # and every 2026-08 PDE capsule ingested them (ENOSPC 2026-08-18; audit
                # showed no agent read them — vector closed here).
                "paper_runs", "paper_runs*"]


# Cloud-synced paths have bitten this project twice: Box (capsules are multi-GB each ->
# disk-fill -> the provider evicted the repo to cloud-only placeholders) and ~/Documents
# (the file provider refused to serve file CONTENT for ~2 days, hiding completed results).
# iar writes GBs per capsule under <project>/.iar, so a synced project dir is never safe.
_SYNCED_MARKERS = ("/Library/CloudStorage/", "/Dropbox/", "/Google Drive",
                   "/OneDrive", "/Box-Box", "/iCloud Drive")


def synced_path_reason(project_dir) -> str | None:
    """Return why `project_dir` looks cloud-synced, or None if it looks safe."""
    p = Path(project_dir).expanduser().resolve()
    s = str(p)
    for m in _SYNCED_MARKERS:
        if m in s:
            return f"path contains {m!r}"
    home = Path.home().resolve()
    for kf in ("Documents", "Desktop"):
        base = home / kf
        if p == base or base in p.parents:
            return (f"lives under ~/{kf}, which macOS file providers (iCloud/Box/OneDrive) "
                    f"manage on this machine")
    return None


def build_agent_command(case: str, arm: str, model: str, timeout,
                        sim_budget=None, phase5: bool = False, phase6: bool = False,
                        phase6_wait: bool = False, phase7: bool = False) -> str:
    """The harness invocation iar renders inside the capsule.

    Uses literal {workspace} placeholders (iar substitutes the capsule snapshot
    root). MUST contain no other literal braces — iar renders via str.format.
    Ensures harness's own dependency (pyyaml) is present; the agent installs the
    rest (jax/numpy/... which evaluate.py then uses) during its run.

    timeout: None means "let the harness resolve it" (case's budget.yaml
        session.max_seconds, else 3600) — the --timeout flag is simply omitted so
        the harness's own resolve_session_limit() decides and stamps run_context.json
        with source="budget"/"default". An int is CLI-explicit and always wins
        (source="cli").
    phase5: False (default) omits the flag entirely — the rendered command, and
        therefore a phase-4 rerun, is byte-identical to before. True appends
        --phase5, which enables ALL phase-5 harness fixes (kill/env/contract;
        see harness/harness.py --help). Granular ablation (--phase5-kill only,
        etc.) is a direct-harness invocation, not a study_run knob.
    """
    prep = "uv pip install -q pyyaml >/dev/null 2>&1 || pip install -q pyyaml >/dev/null 2>&1 || true"
    harness = (
        "python {workspace}/harness/harness.py"
        " --arm " + arm +
        " --model " + shlex.quote(model) +
        " --case {workspace}/cases/" + case +
        " --workspace {workspace}/bench"
    )
    if timeout is not None:
        harness += " --timeout " + str(int(timeout))
    if sim_budget is not None:
        harness += " --sim-budget " + str(int(sim_budget))
    if phase5:
        harness += " --phase5"
    if phase6:
        # Contract wording only (sequester + host grading live in study_run). The
        # phase-6 wording tells the agent "the harness grades on a sequestered set
        # you do not see" — TRUE only for cases with a golden set. Real-data cases
        # (concrete, autoinjector) are graded on the split they ship, so they keep
        # the phase-5 contract, which describes their situation accurately.
        from harness.golden_grade import has_golden
        if has_golden(case):
            harness += " --phase6"
    if phase6_wait:
        harness += " --phase6-wait"   # environment fix, every case and arm
    if phase7:
        # Phase 7: strict-'<' floor line, and the capsule's copy of the case's
        # expected.yaml / budget.yaml loses its comments (they carry calibration
        # tables and baseline scores: a second target number, note 213 rule 3).
        harness += " --phase7"
        prep += "; python {workspace}/harness/strip_case_comments.py {workspace}/cases/" + case
        # Same pinned environment for every agent of a case (harness/p7_env.py); the harness verifies it and refuses
        # to start a session on a mismatch. Corpus cases only: a parked case has no lock file.
        from harness import p7_env
        if case in p7_env.CASES:
            prep += "; " + p7_env.provision_command(case)
    return prep + "; " + harness


# Phase 7 (note 213): analyst-only case files never enter a capsule. They hold
# gate calibrations, baseline scores and pilot results (a second target number),
# and host-side machinery. Nothing in the capsule reads them: bundle.yaml has no
# reader at all; the harness and evaluator read expected.yaml and budget.yaml,
# which stay (comments stripped by harness/strip_case_comments.py at capsule start).
PHASE7_CASE_EXCLUDES = ("pilot", "host", "analysis_baselines.yaml", "README.md", "bundle.yaml",
                        "workspace/sim_calls.jsonl", "workspace/sim_calls.*.jsonl",
                        "workspace/sim_call_log.jsonl", "workspace/.mm_run_id", "workspace/.lock")


# Repo-level study material that used to ride along into every capsule: the case
# catalogue (gates and pass rates of every case), the paper case list, talk slides.
PHASE7_ROOT_EXCLUDES = ("cases/CASES.md", "cases/2026-05-26-paper-case-list.md", "slides", "scratchpad")


def phase7_case_excludes(case: str) -> list:
    extra = []
    f = Path(REPO) / "cases" / case / "capsule_excludes.txt"   # per-case additions (e.g. a raw table holding test rows)
    if f.exists():
        extra = [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return ([f"cases/{case}/{x}" for x in (*PHASE7_CASE_EXCLUDES, "capsule_excludes.txt", *extra)]
            + list(PHASE7_ROOT_EXCLUDES))


def write_phase7_cluster_config(experiment: str, case: str | None = None) -> Path:
    """Gautschi-only copy of the host's cluster config; the capsule runner copies it into each capsule."""
    from harness.p7_cluster import restricted_config
    src = Path(os.environ.get("CLUSTER_SLURM_CONFIG") or Path.home() / ".config" / "cluster-slurm" / "config.json")
    if not src.exists():
        raise SystemExit(f"[abort] --phase7 with cluster passthrough needs a cluster config; none at {src}")
    dst = Path.home() / ".local" / "state" / "study-run" / "cluster-config" / f"{experiment}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(restricted_config(json.loads(src.read_text()), case), indent=2))
    return dst


def build_iar_command(case, arm, runs, model, timeout, experiment,
                      iar=IAR, project_dir=REPO, sim_budget=None,
                      cluster_passthrough="auto", phase5: bool = False, phase6: bool = False,
                      phase6_wait: bool = False, phase7: bool = False):
    excludes = STD_EXCLUDES + arm_capsule_excludes(arm, project_root=project_dir)
    # Snapshot ONLY the target case — other cases (esp. kelvin-helmholtz's ~8GB
    # of test tensors) would bloat every capsule and fill the disk.
    cases_dir = Path(project_dir) / "cases"
    if cases_dir.exists():
        excludes += [f"cases/{d.name}" for d in sorted(cases_dir.iterdir())
                     if d.is_dir() and d.name != case]
    # Skills reach the agent by REGISTRATION (iar --skill NAME -> the capsule's
    # CLAUDE_CONFIG_DIR/skills/NAME), the way a user installs them, so Claude lists each
    # description and invokes by name. The workspace skills/ tree is excluded entirely,
    # so this list IS the arm's capability boundary.
    registered = arm_registered_skills(arm)
    cmd = [
        sys.executable, str(iar), "run",
        "--project-dir", str(project_dir),
        "--experiment", experiment,
        "--runs", str(int(runs)), "--parallel", "1",
        "--network", "allow", "--git-mode", "block",
        # PDE/cluster cases: the agent dispatches data-gen + training to SLURM via the
        # cluster-slurm skill, so the capsule needs the mounted cluster config + SSH
        # passthrough. Default 'auto' (iar activates it when cluster-slurm is present);
        # pass 'on' to force it for the PDE stratum.
        "--cluster-passthrough", cluster_passthrough,
        "--task", f"harness-driven {arm} run for {case} (see harness/harness.py)",
        "--agent-command", build_agent_command(case, arm, model, timeout, sim_budget,
                                               phase5=phase5, phase6=phase6, phase6_wait=phase6_wait,
                                               phase7=phase7),
    ]
    for name in registered:
        cmd += ["--skill", name]
    if phase6:  # appended LAST so a phase-5 command is a strict prefix
        # Phase 6: the golden test set must never enter the capsule (policy note
        # §2.4). Only cases with a golden_manifest.json are sequestered.
        from harness.golden_grade import sequester_excludes
        excludes += sequester_excludes(case)
    if phase7:
        excludes += phase7_case_excludes(case)
    for pat in excludes:
        cmd += ["--exclude", pat]
    return cmd, excludes


def main():
    p = argparse.ArgumentParser(description="Launch one iar (case, arm) experiment via the harness onion.")
    p.add_argument("--case", required=True, help="Case name under cases/ (e.g. branin-surrogate).")
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--runs", type=int, default=1)
    # PIN THE MODEL EXPLICITLY — never a floating alias. `opus` silently re-resolved
    # from claude-opus-4-8 to claude-opus-5 mid-study on 2026-07-24 ~17:15Z, splitting
    # the cheap block across two models (41/144 runs on 4-8) and confounding the
    # ultrahigh arm contrast. A pinned id makes the apparatus reproducible and immune
    # to the next model rollout. See notes/130-arms-and-skill-delivery.md.
    p.add_argument("--effort", default="high",
                   help="Reasoning effort the study REQUIRES. study_run refuses to launch "
                        "unless the settings.json the capsule will receive matches "
                        "(default: high). Not a setter — a guard against silent drift.")
    # Phase 7 (2026-11-20, note 212): pin moved from claude-opus-5 to claude-opus-5-5.
    p.add_argument("--model", default="claude-opus-5-5",
                   help="Model id. Pin an explicit id (default claude-opus-5-5); do NOT use a "
                        "floating alias like 'opus' — it re-resolves when a new model ships.")
    p.add_argument("--timeout", type=int, default=None,
                   help="Per-run agent timeout (s). Default: let the harness resolve "
                        "the per-case budget.yaml session.max_seconds.")
    p.add_argument("--sim-budget", type=int, default=None,
                   help="Override the simulator-call budget for all arms (calibration sweeps).")
    p.add_argument("--experiment", default=None, help="iar experiment id (default: smoke-<arm>-<case>).")
    p.add_argument("--dry-run", action="store_true", help="Print the assembled command; create no capsule.")
    p.add_argument("--allow-synced-path", action="store_true",
                   help="Launch even if the project dir looks cloud-synced (unsafe: "
                        "capsules are multi-GB and the provider may evict or refuse reads).")
    p.add_argument("--no-cred-refresh", action="store_true",
                   help="Skip the pre-launch Keychain->.credentials.json re-export.")
    p.add_argument("--cluster-passthrough", choices=("auto", "on", "off"), default="auto",
                   help="Mount the cluster-slurm config + SSH passthrough into the capsule so "
                        "the agent can dispatch SLURM jobs. 'auto' activates when cluster-slurm "
                        "is present (all arms now); pass 'on' to force it for the PDE stratum.")
    p.add_argument("--phase5", action="store_true",
                   help="Enable the phase-5 harness fixes inside the capsule "
                        "(process-tree kill hardening, environment notes + "
                        "TMPPREFIX heredoc fix, non-destructive reproduce.py "
                        "contract). Default off: without it the rendered "
                        "agent-command — and thus a phase-4 rerun — is "
                        "byte-identical to before. Full effect also needs the "
                        "phase-5 iar seatbelt profile line; see "
                        "notes/180-phase5-harness-and-pilots.md.")
    p.add_argument("--phase6", action="store_true",
                   help="Phase-6 evaluation contract: exclude the case's golden test set "
                        "from the capsule snapshot and, after all runs finish, grade each "
                        "deliverable HOST-SIDE against the golden set (harness/golden_grade.py). "
                        "The in-capsule evaluation is kept as a self-check only. Default off: "
                        "without it the rendered command is byte-identical to phase 5.")
    p.add_argument("--phase6-wait", action="store_true",
                   help="Forward the phase-6 wait fix to the in-capsule harness (raised Bash "
                        "timeout + iar-bg env note). Apparatus change adopted 2026-09-10 for the "
                        "PDE stratum; the cheap stratum ran without it.")
    p.add_argument("--phase7", action="store_true",
                   help="Phase-7 apparatus (implies --phase5 --phase6 --phase6-wait): refuse to "
                        "launch unless the case has a verified sequestered golden set on this "
                        "host; keep analyst-only case files (pilot/, host/, analysis_baselines.yaml, "
                        "README.md, bundle.yaml, capsule_excludes.txt entries) out of the capsule; "
                        "strip comments from the capsule's expected.yaml/budget.yaml; state the "
                        "grader's strict '<' in the floor line.")
    p.add_argument("--auth", choices=("auto", "subscription", "foundry"), default="auto",
                   help="Auth backend. Default 'auto': subscription (OAuth) unless its ~8h "
                        "token would expire mid-cell, then Foundry (API key). 'foundry' forces "
                        "the API key — use it for long multi-cell batches. 'subscription' forces "
                        "OAuth. (IAR_USE_FOUNDRY=1 in the env still forces Foundry.)")
    args = p.parse_args()

    case_dir = REPO / "cases" / args.case
    if not case_dir.exists():
        p.error(f"case not found: {case_dir}")
    if args.phase7:
        args.phase5 = args.phase6 = args.phase6_wait = True
        # A phase-7 run is ALWAYS graded host-side on a sequestered set. Without the
        # arrays on this host, sequestration and grading used to switch off silently.
        from harness.golden_grade import has_golden, verify_golden
        if not has_golden(args.case):
            p.error(f"--phase7: no golden set for {args.case} on this host "
                    f"(need cases/{args.case}/workspace/golden_manifest.json, X_test.npy, Y_test.npy)")
        try:
            verify_golden(args.case)
        except Exception as e:
            p.error(f"--phase7: golden set for {args.case} fails its manifest: {e}")
    if not IAR.exists():
        p.error(f"iar script not found: {IAR}")
    experiment = _slug(args.experiment or f"smoke-{args.arm}-{args.case}")
    if args.phase7:
        # the runs ledger (harness/p7_ledger.py): a counting id is one run of its own cell, and never beyond the plan
        from harness import p7_ledger
        p7_ledger.refuse_if_full(experiment, args.case, args.arm, args.runs)

    # resolve_auth needs a NUMERIC worst-case timeout even when --timeout was left
    # unset (args.timeout=None, resolved later by the harness itself). Don't invent
    # a second reader for the declaration — reuse the harness's own resolver so this
    # estimate and the harness's enforced value can never disagree.
    effective_timeout, _timeout_source = resolve_session_limit(case_dir, args.timeout)

    # Resolve the auth backend BEFORE building/launching: it sets IAR_USE_FOUNDRY, which
    # the child iar process inherits and refresh_subscription_credentials() reads.
    resolve_auth(args.auth, args.runs, effective_timeout)
    # effort is decided by the settings file the auth backend selects -> verify AFTER auth
    effort = require_effort(args.effort)
    if args.phase7:
        # one model, one effort, one Claude Code version for the whole corpus (harness/p7_pins.json);
        # the harness re-checks inside the capsule before every run and audits the transcript after
        from harness import p7_pins
        try:
            _pins = p7_pins.preflight(args.model, effort)
        except p7_pins.PinMismatch as e:
            print(f"[pins] ABORT: {e}", file=sys.stderr)
            raise SystemExit(2)
        print(f"[pins] model {_pins['model']}, effort {_pins['effort']}, Claude Code {_pins['claude_code_version']}")

    cmd, excludes = build_iar_command(
        args.case, args.arm, args.runs, args.model, args.timeout, experiment,
        sim_budget=args.sim_budget, cluster_passthrough=args.cluster_passthrough,
        phase5=args.phase5, phase6=args.phase6, phase6_wait=args.phase6_wait,
        phase7=args.phase7)

    print("=" * 70)
    print(f"STUDY RUN — {ARM_LABELS[args.arm]}")
    print("=" * 70)
    print(f"case:       {args.case}")
    print(f"arm:        {args.arm}   model: {args.model}   runs: {args.runs}")
    print(f"timeout:    " + (f"{args.timeout}s (cli)" if args.timeout is not None
                              else f"~{effective_timeout}s (source: {_timeout_source})"))
    print(f"experiment: {experiment}")
    if args.phase5:
        print("phase5:     ON (kill hardening + env notes/TMPPREFIX + contract)")
    if args.phase7:
        print("phase7:     ON (golden set verified; analyst-only case files excluded; yaml comments stripped; strict '<' floor)")
    if args.phase6_wait:
        print("phase6-wait: ON (Bash timeout 5/30 min + iar-bg env note)")
    if args.phase6:
        from harness.golden_grade import has_golden
        print(f"phase6:     ON (golden set sequestered from capsule; host-side golden grading"
              f"{'' if has_golden(args.case) else ' — WARNING: no golden set for this case'})")
    print(f"registered skills (capability by construction): {arm_registered_skills(args.arm)}")
    print(f"arm excludes: {arm_capsule_excludes(args.arm)}")
    print(f"all excludes: {excludes}")
    print("-" * 70)
    print("iar command:")
    print("  " + " ".join(shlex.quote(c) for c in cmd))
    print("=" * 70)

    if args.dry_run:
        print("dry-run: no capsule created.")
        return
    reason = synced_path_reason(REPO)
    if reason and not args.allow_synced_path:
        print(f"[abort] project dir looks CLOUD-SYNCED: {REPO}\n"
               f"        {reason}.\n"
        "        iar writes multi-GB capsules under .iar/ — syncing them has twice caused\n"
        "        disk-fill/eviction and a 2-day read outage. Move the repo to plain local\n"
        "        disk (e.g. ~/dev/surrogate-skill), or pass --allow-synced-path.",
              file=sys.stderr)
        raise SystemExit(2)

    if not args.no_cred_refresh:
        refresh_subscription_credentials()
    if args.phase7 and args.cluster_passthrough != "off":
        os.environ["CLUSTER_SLURM_CONFIG"] = str(write_phase7_cluster_config(experiment, args.case))
    rc = subprocess.run(cmd).returncode
    if args.phase6:
        # Grade host-side regardless of iar's return code: a batch with one bad
        # run still has gradeable siblings. Errors are recorded per run, never raised.
        from harness.golden_grade import grade_experiment, has_golden
        exp_dir = REPO / ".iar" / "experiments" / experiment
        if not has_golden(args.case):
            print(f"[golden] no golden set for {args.case}; in-capsule self-check stands", file=sys.stderr)
        elif exp_dir.exists():
            print("=" * 70); print("HOST-SIDE GOLDEN GRADING"); print("=" * 70)
            grade_experiment(exp_dir, args.case)
    sys.exit(rc)


if __name__ == "__main__":
    main()
