"""Tests for the DR reconstruction lower-bound veto."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema import DAG, Node, Artifact  # noqa: E402
import veto as V  # noqa: E402


def _manifest(field, *, val=None, test=None):
    rec = {}
    if val is not None:
        rec["val_nrmse"] = val
    if test is not None:
        rec["test_nrmse"] = test
    return {"kind": "dr_manifest", "output_name": field, "rank": 3, "reconstruction": rec}


# --- the core comparison ------------------------------------------------------

def test_veto_fires_when_recon_floor_exceeds_threshold():
    f = V.dr_reconstruction_veto(_manifest("u", test=0.12), threshold=0.05)
    assert f is not None and f["rule_id"] == "dr_recon_lower_bound"
    assert f["hard_gate"] is True and f["veto"] is True
    assert f["field"] == "u" and f["recon_floor"] == 0.12


def test_no_veto_when_recon_floor_below_threshold():
    assert V.dr_reconstruction_veto(_manifest("u", test=0.01), threshold=0.05) is None


def test_prefers_test_over_val_floor():
    field, floor = V.recon_floor(_manifest("u", val=0.2, test=0.03))
    assert (field, floor) == ("u", 0.03)        # test split bounds the final test metric


def test_margin_suppresses_a_borderline_veto():
    # floor 0.052 just over threshold 0.05 -> veto at margin 0, but NOT at 10% margin
    assert V.dr_reconstruction_veto(_manifest("u", test=0.052), threshold=0.05) is not None
    assert V.dr_reconstruction_veto(_manifest("u", test=0.052), threshold=0.05, margin=0.1) is None


def test_no_recon_recorded_is_no_veto():
    assert V.dr_reconstruction_veto(_manifest("u"), threshold=0.05) is None


# --- over a DAG of reduce nodes ----------------------------------------------

def _dag_with_two_reduce(base, recon_a, recon_b):
    base = Path(base)
    for name, r in (("dr_a", recon_a), ("dr_b", recon_b)):
        run = base / name / "run"
        run.mkdir(parents=True)
        (run / "dr_manifest.json").write_text(json.dumps(_manifest(name[-1], test=r)))
    nodes = [
        Node("reduce_a", "reduce", outputs=[Artifact("dr", "DRManifest", "dr_a/run")], status="done"),
        Node("reduce_b", "reduce", outputs=[Artifact("dr", "DRManifest", "dr_b/run")], status="done"),
    ]
    return DAG(id="mf", base_dir=str(base), nodes=nodes, edges=[])


def test_lower_bound_vetoes_flags_only_the_bad_field():
    d = _dag_with_two_reduce(tempfile.mkdtemp(), recon_a=0.005, recon_b=0.09)
    report = V.lower_bound_vetoes(d, threshold=0.02)
    assert report["checked"] == 2 and report["ok"] is False
    assert [v["field"] for v in report["vetoes"]] == ["b"]    # only field b's basis is too coarse
    assert any(e["event"] == "veto" for e in d.events)        # ledgered


def test_lower_bound_vetoes_clean_when_all_bases_adequate():
    d = _dag_with_two_reduce(tempfile.mkdtemp(), recon_a=0.005, recon_b=0.008)
    report = V.lower_bound_vetoes(d, threshold=0.02)
    assert report["ok"] is True and report["vetoes"] == []


def test_only_done_reduce_nodes_are_checked():
    base = Path(tempfile.mkdtemp())
    run = base / "dr_a" / "run"; run.mkdir(parents=True)
    (run / "dr_manifest.json").write_text(json.dumps(_manifest("a", test=0.5)))
    d = DAG(id="x", base_dir=str(base),
            nodes=[Node("reduce_a", "reduce",
                        outputs=[Artifact("dr", "DRManifest", "dr_a/run")], status="pending")],
            edges=[])
    report = V.lower_bound_vetoes(d, threshold=0.02)
    assert report["checked"] == 0 and report["ok"] is True    # not done -> not yet judged


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn(); print(f"PASS {name}")
        except AssertionError as e:
            failed += 1; print(f"FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
