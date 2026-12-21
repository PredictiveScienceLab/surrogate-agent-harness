"""Regression test for the generated decode.py companion.

The DR run dir contains a saved-model `pca/` DIRECTORY that shadows `pca.py` as a
namespace package. A real field surrogate imports the generated `decode.py` from a
FRESH process at eval time (the harness evaluator), so the companion must resolve the
real pca.py despite the shadow. This reproduces that exact scenario (found by the
heat-field end-to-end build, 2026-06-26) and asserts a clean-process import works.
"""

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, _SCRIPTS)

from pca import fit_pca, save_pca  # noqa: E402
from dr_manifest import write_pca_decode_companion  # noqa: E402


def _make_run_dir():
    """Fit a tiny PCA, save it (creating the shadowing pca/ dir), write decode.py."""
    d = Path(tempfile.mkdtemp())
    run = d / "run"
    run.mkdir()
    rng = np.random.default_rng(0)
    # rank-2 data in 8 dims so fit is trivial and exact
    Z = rng.normal(size=(40, 2))
    B = rng.normal(size=(2, 8))
    Y = Z @ B
    pca = fit_pca(Y, variance_target=0.999)
    save_pca(pca, str(run / "pca"))                 # <-- creates run/pca/ (the shadow)
    write_pca_decode_companion(str(run), _SCRIPTS)  # <-- decode.py points at the real pca.py
    return run


def test_decode_companion_imports_in_fresh_process():
    run = _make_run_dir()
    assert (run / "pca").is_dir()        # the shadowing dir is present
    assert (run / "decode.py").exists()
    # Import decode.py in a CLEAN interpreter (no pre-imported pca) — the real deploy path.
    prog = textwrap.dedent(f"""
        import sys, numpy as np
        sys.path.insert(0, {str(run)!r})
        from decode import decode
        Y = np.asarray(decode(np.zeros((3, 2))))
        print(Y.shape[0], Y.shape[1])
    """)
    out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
    assert out.returncode == 0, f"fresh-process decode import failed:\n{out.stderr}"
    rows, cols = out.stdout.split()
    assert (int(rows), int(cols)) == (3, 8)


def test_decode_companion_survives_a_pre_cached_namespace_shadow():
    # Even if a namespace-package `pca` is imported BEFORE decode.py (the original
    # failure: the shadow gets cached), the companion must drop it and find pca.py.
    run = _make_run_dir()
    prog = textwrap.dedent(f"""
        import sys, numpy as np
        sys.path.insert(0, {str(run)!r})   # run/ first: `import pca` here finds the pca/ namespace dir
        import pca                          # cache the namespace shadow (no __file__)
        assert getattr(pca, "__file__", None) is None
        from decode import decode           # must recover the real pca.py anyway
        print(np.asarray(decode(np.zeros((2, 2)))).shape[1])
    """)
    out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
    assert out.returncode == 0, f"decode did not survive a cached shadow:\n{out.stderr}"
    assert int(out.stdout.strip()) == 8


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
