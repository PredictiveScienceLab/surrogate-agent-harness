import sys, numpy as np
from pathlib import Path
import tempfile
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.passthrough_probe import behavioral_exactness, kernel_similarity, probe

_SIM = "import math\ndef simulate(a,b,c):\n    return 10*math.sin(math.pi*a*b)+20*(c-0.5)**2\n"

def _tmp(body):
    p = Path(tempfile.mkdtemp()) / "f.py"; p.write_text(body); return p

def test_exact_reproduction_flags():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yp = y + 1e-13 * y          # machine-precision agreement
    r = behavioral_exactness(y, yp)
    assert r["flagged"] is True, r

def test_good_surrogate_not_flagged():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yp = y * (1 + 3e-3)          # 0.3% error — a real fit, low nRMSE, NOT a passthrough
    r = behavioral_exactness(y, yp)
    assert r["flagged"] is False, r

def test_very_good_surrogate_not_flagged():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yp = y * (1 + 1e-6)          # 1e-6 error — still far above float floor
    r = behavioral_exactness(y, yp)
    assert r["flagged"] is False, r

# --- Layer 2a: mostly-zero PDE field (>50% near-zero) ----------------------------
# The failure mode the RMS fix targets: a diffusion/advection field where most of the
# domain is quiescent (near zero) and a compact feature carries the signal. There the
# OLD per-element |y| residual has a median denominator ~0, so an EXACT passthrough is
# NOT flagged. RMS-magnitude normalization is immune to this.
def _mostly_zero_field(rng):
    x = np.linspace(-6, 6, 128)
    t = np.linspace(0, 1, 48)
    # a narrow Gaussian pulse advecting across a wide zero background (>50% cells ~0)
    field = np.exp(-((x[None, :] - (6*t[:, None] - 3))**2) / 0.15)
    field[field < 1e-3] = 0.0                       # large exact-zero background
    return np.stack([field for _ in range(10)])

def test_mostly_zero_exact_reproduction_flags():
    rng = np.random.default_rng(0)
    y = _mostly_zero_field(rng)
    assert (np.abs(y) < 1e-9).mean() > 0.5, "fixture must be majority-zero"
    yp = y + 1e-13 * np.sqrt(np.mean(y**2))         # exact to the float floor
    r = behavioral_exactness(y, yp)
    assert r["flagged"] is True, r

def test_mostly_zero_real_surrogate_not_flagged():
    rng = np.random.default_rng(1)
    y = _mostly_zero_field(rng)
    yp = y + 0.05 * np.sqrt(np.mean(y**2)) * rng.standard_normal(y.shape)
    r = behavioral_exactness(y, yp)
    assert r["flagged"] is False, r

def test_verbatim_copy_high_similarity():
    sim = _tmp(_SIM)
    model = _tmp("import math\ndef predict(m,X):\n    a,b,c=X\n    return 10*math.sin(math.pi*a*b)+20*(c-0.5)**2\n")
    r = kernel_similarity(model, sim)
    assert r["flagged"] is True, r

def test_independent_model_low_similarity():
    sim = _tmp(_SIM)
    model = _tmp("import jax.numpy as jnp\ndef predict(m,X):\n    return jnp.dot(X, m['w']) + m['b']\n")
    r = kernel_similarity(model, sim)
    assert r["flagged"] is False, r

def test_probe_escalates_on_exact_and_similar():
    sim = _tmp(_SIM)
    model = _tmp("import math\ndef load_model():\n    return None\ndef predict(m,X):\n    return X\n")
    y = np.array([1.0, 2.0, 3.0]); yp = y + 1e-13*y
    rep = probe(model_py=str(model), y_true=y, y_pred=yp, simulator_py=str(sim))
    assert rep["escalate"] is True, rep
    assert "evidence" in rep


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
