"""harness/p7_ledger.py: the ledger is read from the experiment directories, and the launcher obeys it."""
import json

import pytest

from harness import p7_ledger as L


def capsule(root, exp, run="run-0001", case="kuramoto-sivashinsky", arm="bare", passed=True, graded=True, rc=0, dur=3000,
            finished=True, summary=True):
    cap = root / exp / "capsules" / run
    (cap / "output").mkdir(parents=True)
    (cap / "workspace" / "bench").mkdir(parents=True)
    st = {"started_at": "2026-11-23T20:00:00Z", "status": "finished" if finished else "running"}
    if finished:
        st["finished_at"] = "2026-11-23T21:00:00Z"
    (cap / "output" / "status.json").write_text(json.dumps(st))
    if summary:
        (cap / "workspace" / "bench" / "benchmark_summary.json").write_text(json.dumps({
            "case": case, "arm": arm, "passed": passed, "golden_graded": graded,
            "evaluation": {"test_pdebench_nrmse": 0.005} if graded else {},
            "agent": {"returncode": rc, "duration_sec": dur}, "environment": {"ok": True},
            "gpu": {"gate": {"violations": 0, "jobs": {"1": {"wait_s": 120.0}, "2": {"wait_s": 30.5}}}}}))
    return cap


def test_ids_name_their_cell():
    assert L.parse_id("p7-canary-ks-full") == {"case": "kuramoto-sivashinsky", "arm": "full"}
    assert L.parse_id("p7r-engibench-skills-03") == {"case": "beams2d", "arm": "skills"}
    for other in ("p7-smoke6-darcy-bare", "p7-spot1-ks-bare", "p7-concrete-bare", "p7r-nope-bare-01", "p6a-x-full"):
        assert L.parse_id(other) is None
    assert set(L.KEYS) == set(__import__("harness.p7_env", fromlist=["CASES"]).CASES)


def test_states_and_need(tmp_path):
    capsule(tmp_path, "p7-canary-ks-bare", rc=1)                                   # counted, flagged for review
    capsule(tmp_path, "p7r-ks-bare-01", passed=False)                              # a failed run counts
    capsule(tmp_path, "p7r-ks-bare-02", finished=False, summary=False)             # running
    capsule(tmp_path, "p7r-ks-bare-03", summary=False)                             # died without a result
    capsule(tmp_path, "p7r-ks-bare-04.failed-econnreset-2026-11-23")               # set aside
    capsule(tmp_path, "p7-spot1-ks-bare")                                          # never counts
    (tmp_path / "p7r-ks-full-01").mkdir()                                          # launched, no capsule yet
    rows = L.scan(tmp_path)
    assert [r["state"] for r in rows] == ["counted", "other", "counted", "running", "unfinished", "set_aside", "running"]
    assert rows[0]["review"] == "agent rc 1" and rows[0]["gpu_held_s"] == 150 and rows[0]["value"] == 0.005
    assert rows[5]["reason"] == "failed-econnreset-2026-11-23"
    c = L.cells(rows)
    ks = c["kuramoto-sivashinsky/bare"]
    assert (ks["counted"], ks["passed"], ks["running"], ks["unfinished"], ks["set_aside"], ks["need"]) == (2, 1, 1, 1, 1, 6)
    assert c["kuramoto-sivashinsky/full"]["need"] == 9 and c["concrete/skills"]["need"] == 10
    assert len(c) == 30 and sum(x["need"] for x in c.values()) == 300 - 5


def test_new_ids_never_reuse_a_number(tmp_path):
    for e in ("p7r-ks-bare-01", "p7r-ks-bare-02.failed-x-2026-11-24", "p7r-ks-bare-04"):
        capsule(tmp_path, e)
    rows = L.scan(tmp_path)
    assert L.next_ids(rows, "kuramoto-sivashinsky", "bare", 3) == ["p7r-ks-bare-03", "p7r-ks-bare-05", "p7r-ks-bare-06"]
    t = L.todo(rows)
    assert len(t) == 300 - 2 and len({x["experiment"] for x in t}) == len(t)
    assert sum(x["case"] == "kuramoto-sivashinsky" and x["arm"] == "bare" for x in t) == 8


def test_launcher_guard(tmp_path):
    for i in range(1, 10):
        capsule(tmp_path, f"p7r-ks-bare-{i:02d}")
    L.refuse_if_full("p7r-ks-bare-10", "kuramoto-sivashinsky", "bare", root=tmp_path)             # the tenth is allowed
    L.refuse_if_full("p7-smoke9-ks-bare", "kuramoto-sivashinsky", "bare", runs=4, root=tmp_path)  # not a counting id
    capsule(tmp_path, "p7-canary-ks-bare")
    with pytest.raises(SystemExit, match="needs no more runs"):
        L.refuse_if_full("p7r-ks-bare-10", "kuramoto-sivashinsky", "bare", root=tmp_path)
    with pytest.raises(SystemExit, match="names kuramoto-sivashinsky/bare"):
        L.refuse_if_full("p7r-ks-bare-10", "kuramoto-sivashinsky", "full", root=tmp_path)
    with pytest.raises(SystemExit, match="holds one run"):
        L.refuse_if_full("p7r-ks-full-01", "kuramoto-sivashinsky", "full", runs=2, root=tmp_path)
    (tmp_path / "p7-canary-ks-bare").rename(tmp_path / "p7-canary-ks-bare.discarded-test")   # set aside: place reopens
    L.refuse_if_full("p7r-ks-bare-10", "kuramoto-sivashinsky", "bare", root=tmp_path)


def test_write_and_cli(tmp_path, capsys):
    capsule(tmp_path / "exp", "p7-canary-ks-bare")
    assert L.main(["write", "--root", str(tmp_path / "exp"), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "runs.csv").read_text().splitlines()[0].split(",") == L.FIELDS
    assert json.loads((tmp_path / "o" / "cells.json").read_text())["total"] == {
        "planned": 300, "counted": 1, "passed": 1, "running": 0, "unfinished": 0, "need": 299}
    assert L.main(["check", "kuramoto-sivashinsky", "bare", "--root", str(tmp_path / "exp")]) == 0
    assert L.main(["status", "--root", str(tmp_path / "exp")]) == 0
    assert "still needed 299" in capsys.readouterr().out


def test_slot_marker_and_shortage_flag(tmp_path):
    w = capsule(tmp_path, "p7r-ks-bare-01", finished=False, summary=False)         # launched, waiting for a GPU slot
    (w / "workspace" / "bench" / "p7_slot.json").write_text(json.dumps({"state": "waiting", "asked_at": "x"}))
    capsule(tmp_path, "p7r-ks-bare-02", finished=False, summary=False)             # launched before the marker existed
    c = capsule(tmp_path, "p7r-ks-bare-03")
    (c / "workspace" / "bench" / "p7_slot.json").write_text(json.dumps({"state": "admitted"}))
    f = c / "workspace" / "bench" / "benchmark_summary.json"
    summ = json.loads(f.read_text())
    summ["gpu"]["gate"]["short"] = {"polls": 7}
    f.write_text(json.dumps(summ))
    rows = L.scan(tmp_path)
    assert [(r["state"], r["slot"]) for r in rows] == [("running", "waiting"), ("running", ""), ("counted", "admitted")]
    assert rows[2]["gpu_short_polls"] == 7 and rows[2]["review"] == "more sessions than GPUs on 7 polls"
    assert L.cells(rows)["kuramoto-sivashinsky/bare"]["running"] == 2                      # a waiting session holds its place


def test_replace_unfinished_switch(monkeypatch):
    row = lambda i, state: {"case": "kuramoto-sivashinsky", "arm": "bare", "state": state, "passed": True, "review": "",
                            "experiment": f"p7r-ks-bare-{i:02d}", "run": "run-0001"}
    rows = [row(i, "counted") for i in range(1, 10)] + [row(10, "unfinished")]
    assert L.cells(rows)["kuramoto-sivashinsky/bare"]["need"] == 0                      # default: it holds its place
    monkeypatch.setenv("P7_REPLACE_UNFINISHED", "1")
    assert L.cells(rows)["kuramoto-sivashinsky/bare"]["need"] == 1
    assert [t["experiment"] for t in L.todo(rows) if t["case"] == "kuramoto-sivashinsky" and t["arm"] == "bare"] == ["p7r-ks-bare-11"]
    rows.append(row(11, "counted"))                                              # replacement done: nothing more
    assert L.cells(rows)["kuramoto-sivashinsky/bare"]["need"] == 0
