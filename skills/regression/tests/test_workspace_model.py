"""Test the UNIFIED harness companion (workspace_model.py) across all three modes.

One file, one `FIELDS` knob: scalar ([]), single reduced field (["f"]), multi-field
([a, b]). Each test builds a minimal workspace — stub regression model(s) that predict a
latent (or, for scalar, the output directly) plus REAL PCA DR run(s) + decode — sets
FIELDS, copies the companion to workspace/model.py, and imports it in a FRESH process
(the harness path). Asserts predict() returns the right ORIGINAL-space shape and is
JAX-differentiable end to end. This locks the composition + path resolution + the
pca-shadow + the per-field sys.modules separation as one unit — the two bugs the
heat-field and beam e2e builds found would each fail a test here.
"""

import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_REG_SCRIPTS = _REPO / "skills" / "regression" / "scripts"
_DR_SCRIPTS = _REPO / "skills" / "dimensionality-reduction" / "scripts"
sys.path.insert(0, str(_DR_SCRIPTS))

from pca import fit_pca, save_pca  # noqa: E402
from dr_manifest import write_pca_decode_companion  # noqa: E402

# load_model(dir) -> M ; predict(M, X) -> latent Z (or scalar output). Keeps the test
# about the COMPANION (composition + paths + decode), not about GP training.
_STUB_REGRESSION_MODEL = '''
from pathlib import Path
import numpy as np
import jax.numpy as jnp

def load_model(path):
    return jnp.asarray(np.load(Path(path) / "W.npy"))

def predict(model, X):
    return jnp.asarray(X) @ model
'''

_P = 8  # field dimension for the reduced cases


def _install_companion(ws, fields):
    """Copy the unified companion to ws/model.py with FIELDS set to `fields`."""
    src = (_REG_SCRIPTS / "workspace_model.py").read_text()
    src = re.sub(r"^FIELDS = .*$", f"FIELDS = {fields!r}", src, count=1, flags=re.M)
    (ws / "model.py").write_text(src)


def _write_reg(reg_dir, W):
    (reg_dir / "regression_run" / "model").mkdir(parents=True)
    (reg_dir / "model.py").write_text(_STUB_REGRESSION_MODEL)
    np.save(reg_dir / "regression_run" / "model" / "W.npy", W)


def _write_dr(run_dir, rank, rng):
    """A real PCA DR run (decode.py + pca/) over a rank-`rank` field."""
    run_dir.mkdir(parents=True)
    Y = rng.normal(size=(60, rank)) @ rng.normal(size=(rank, _P))   # exactly rank
    pca = fit_pca(Y, variance_target=0.999)
    save_pca(pca, str(run_dir / "pca"))
    write_pca_decode_companion(str(run_dir), str(_DR_SCRIPTS))
    return pca.rank


# --- the fresh-process probe: import companion, run predict + grad -------------

def _probe(ws):
    prog = textwrap.dedent(f"""
        import importlib.util, numpy as np, jax, jax.numpy as jnp
        ws = {str(ws)!r}
        spec = importlib.util.spec_from_file_location("agent_model", ws + "/model.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        M = m.load_model()
        X = np.zeros((4, 2))
        Y = np.asarray(m.predict(M, jnp.asarray(X)))
        g = jax.grad(lambda x: jnp.sum(m.predict(M, x[None, :])))(jnp.asarray(X[0]))
        finite = int(bool(np.all(np.isfinite(np.asarray(g)))))
        nonzero = int(float(jnp.linalg.norm(g)) > 0)
        print(Y.ndim, "|", *Y.shape, "|", finite, nonzero)
    """)
    out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
    assert out.returncode == 0, f"companion failed to import/run:\n{out.stderr}"
    ndim_s, _, *rest = out.stdout.split()
    shape = tuple(int(x) for x in rest[:rest.index("|")])
    finite, nonzero = (int(x) for x in rest[rest.index("|") + 1:])
    return int(ndim_s), shape, finite, nonzero


# --- scalar -------------------------------------------------------------------

def test_scalar_mode_predicts_output_directly():
    ws = Path(tempfile.mkdtemp()) / "workspace"
    ws.mkdir(parents=True)
    rng = np.random.default_rng(0)
    _write_reg(ws / "regression", rng.normal(size=(2,)))   # d_in=2 -> scalar
    _install_companion(ws, [])
    ndim, shape, finite, nonzero = _probe(ws)
    assert ndim == 1 and shape == (4,)            # (n,) — no decode, no stack
    assert finite == 1 and nonzero == 1


# --- single reduced field -----------------------------------------------------

def test_single_field_mode_decodes_to_field_space():
    ws = Path(tempfile.mkdtemp()) / "workspace"
    ws.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rank = _write_dr(ws / "dr" / "run", 2, rng)            # un-suffixed layout
    _write_reg(ws / "regression", rng.normal(size=(2, rank)))
    _install_companion(ws, ["temperature"])
    ndim, shape, finite, nonzero = _probe(ws)
    assert ndim == 2 and shape == (4, _P)         # decoded to ORIGINAL field, not latent
    assert finite == 1 and nonzero == 1


# --- multi-field --------------------------------------------------------------

def test_multifield_mode_stacks_per_field():
    ws = Path(tempfile.mkdtemp()) / "workspace"
    ws.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for f, rank in (("fa", 2), ("fb", 3)):        # different intrinsic rank (beam-like)
        r = _write_dr(ws / f"dr_{f}" / "run", rank, rng)
        _write_reg(ws / f"regression_{f}", rng.normal(size=(2, r)))
    _install_companion(ws, ["fa", "fb"])
    ndim, shape, finite, nonzero = _probe(ws)
    assert ndim == 3 and shape == (4, 2, _P)      # (n, n_fields, field) — separate decoders
    assert finite == 1 and nonzero == 1


# --- error path ---------------------------------------------------------------

def test_reduced_mode_errors_clearly_without_dr_run():
    ws = Path(tempfile.mkdtemp()) / "workspace"
    ws.mkdir(parents=True)
    (ws / "regression").mkdir()
    (ws / "regression" / "model.py").write_text(_STUB_REGRESSION_MODEL)
    _install_companion(ws, ["temperature"])       # asks for a field but no DR run exists
    prog = (f"import importlib.util; s=importlib.util.spec_from_file_location('m', "
            f"{str(ws / 'model.py')!r}); m=importlib.util.module_from_spec(s); "
            f"s.loader.exec_module(m)")
    out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
    assert out.returncode != 0
    assert "could not locate DR run" in out.stderr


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
