"""Unit tests for the cluster-side ledger/cap logic (no FEniCS, no network)."""
import json, multiprocessing as mp, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mm_meter as m


def recs(n, start=0):
    return [dict(idx=start + i, fidelity="fine") for i in range(n)]


def test_cap_rules():
    assert m.cap_for("abc", "fine", {}) == 150
    assert m.cap_for("abc", "coarse", {}) is None
    assert m.cap_for("abc", "fine", {"MM_FINE_CAP": "3"}) == 150       # env ignored for real run ids
    assert m.cap_for("smoke-1", "fine", {"MM_FINE_CAP": "3"}) == 3
    assert m.cap_for("smoke-1", "fine", {}) == 150
    assert m.cap_for("golden", "fine", {}) == 200
    assert m.cap_for("golden10k", "fine", {}) == 9800


def test_run_id_validation():
    assert m.valid_run_id("abc-1_x")
    for bad in ("", "../x", "a b", "-x", "x" * 65):
        assert not m.valid_run_id(bad)
    with pytest.raises(ValueError):
        m.reserve("/nonexistent", "../x", "fine", recs(1), 5)


def test_refuses_atomically(tmp_path):
    assert m.reserve(str(tmp_path), "r", "fine", recs(4), 5) == 4
    with pytest.raises(m.CapExceeded):
        m.reserve(str(tmp_path), "r", "fine", recs(2), 5)
    assert m.count_records(str(tmp_path / "ledgers/r/fine.jsonl")) == 4      # nothing written by the refused request
    assert m.reserve(str(tmp_path), "r", "fine", recs(1), 5) == 5
    with pytest.raises(m.CapExceeded):
        m.reserve(str(tmp_path), "r", "fine", recs(1), 5)


def test_coarse_uncapped_and_separate(tmp_path):
    m.reserve(str(tmp_path), "r", "fine", recs(5), 5)
    assert m.reserve(str(tmp_path), "r", "coarse", recs(1000), None) == 1000
    assert m.count_records(str(tmp_path / "ledgers/r/fine.jsonl")) == 5


def _worker(args):
    root, k = args
    try:
        m.reserve(root, "r", "fine", recs(3, 3 * k), 30)
        return 1
    except m.CapExceeded:
        return 0


def test_parallel_workers_cannot_overshoot(tmp_path):
    with mp.Pool(8) as p:
        ok = p.map(_worker, [(str(tmp_path), k) for k in range(20)])
    assert sum(ok) == 10                                                   # 10 x 3 = 30 = cap
    assert m.count_records(str(tmp_path / "ledgers/r/fine.jsonl")) == 30


def test_stale_lock_is_taken_over(tmp_path):
    d = tmp_path / "ledgers/r"; (d / ".lock").mkdir(parents=True)
    import os; os.utime(d / ".lock", (1, 1))
    assert m.reserve(str(tmp_path), "r", "fine", recs(1), 5) == 1
