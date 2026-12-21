"""Harness deliverable: workspace/model.py — the unified surrogate companion.

Copy this file to `workspace/model.py`. ONE setting, `FIELDS`, selects the mode; the
companion bridges the regression skill (and, for reduced outputs, the DR `decode`) to
the harness contract, returning predictions in the ORIGINAL output space — pure JAX,
differentiable w.r.t. X:

    load_model()       -> M
    predict(model, X)  -> Y

Modes — set `FIELDS`:

    FIELDS = []                  SCALAR surrogate, no DR.   Y = regression.predict(X)
    FIELDS = ["temperature"]     SINGLE reduced field.      Y = decode(GP.predict(X)),
                                 shape (n, *field).  (the name is just a label here)
    FIELDS = ["defl", "moment"]  MULTI-field, each reduced SEPARATELY. Per-field
                                 decode(GP.predict(X)) stacked on axis 1 ->
                                 (n, n_fields, *field), in FIELDS order — which MUST
                                 match the evaluator's `Y_test` axis-1 order.

Layout it expects (resolved per field `<f>`; a SINGLE field also accepts the
un-suffixed `regression/` + `dr/run` names):

    regression[_<f>]/model.py
    regression[_<f>]/regression_run/model/
    dr[_<f>]/run/                       (reduced outputs only: decode.py + pca|vae)

Why this is not a plain `import` (it folds in two bugs the e2e builds caught):
  * Each unit's regression `model.py` and DR `decode.py` is loaded by FILE PATH
    (`spec_from_file_location`) under a UNIQUE module name, so two fields' `model` /
    `decode` modules never collide in `sys.modules` (the multi-field collision).
  * The DR `decode.py` self-resolves the real `pca.py`, handling the saved `pca/`
    DIRECTORY that would otherwise shadow it as a namespace package (the decode-shadow).

Field / image INPUTS reduced with `encode_inputs.py`: copy `input_encoder.py` and
`input_encoder.npz` next to this file. When they are present, predict() encodes the raw
X to scores first, so the model still takes the case's own input. Absent = X is used as is.

For a scalar surrogate the result is identical to predicting the regression output
directly; for reduced outputs it composes the GP with the DR `decode` end to end.
"""

import importlib.util
from pathlib import Path

import jax.numpy as jnp

_HERE = Path(__file__).resolve().parent

# ── configure for your build (see the module docstring) ──────────────────────
FIELDS = []


def _load_module(name, path):
    """Load a .py by file path under a unique module name (no sys.path / name clash)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _first_dir(candidates, must_contain, what):
    for rel in candidates:
        d = (_HERE / rel).resolve()
        if (d / must_contain).exists():
            return d
    raise FileNotFoundError(
        f"unified companion: could not locate {what} — looked for a directory containing "
        f"`{must_contain}` among {list(candidates)} relative to {_HERE}. Check `FIELDS` "
        "and your build layout.")


def _unit(field, *, single):
    """Resolve one output unit -> (regression module, model dir, decode fn or None)."""
    if field is None:                                  # scalar: no DR
        reg_dir = _first_dir(["regression"], "model.py", "the regression model")
        decode, uniq = None, "scalar"
    else:
        reg_cands = [f"regression_{field}"] + (["regression"] if single else [])
        reg_dir = _first_dir(reg_cands, "model.py", f"regression for field '{field}'")
        dr_cands = [f"dr_{field}/run", f"../dr_{field}/run", f"reduction_{field}/run"]
        if single:                                     # accept the un-suffixed layout
            dr_cands += ["dr/run", "../dr/run", "reduction/run", "../reduction/run"]
        dr_run = _first_dir(dr_cands, "decode.py", f"DR run for field '{field}'")
        decode = _load_module(f"decode_{field}", dr_run / "decode.py").decode
        uniq = field
    reg = _load_module(f"reg_{uniq}", reg_dir / "model.py")
    return reg, str(reg_dir / "regression_run" / "model"), decode


# Build the per-unit plan once, at import. STACK only for genuinely multi-field output
# (a single field returns (n, *field), NOT (n, 1, *field)).
if not FIELDS:
    _UNITS, _STACK = [_unit(None, single=True)], False
else:
    _single = len(FIELDS) == 1
    _UNITS = [_unit(f, single=_single) for f in FIELDS]
    _STACK = not _single


# Optional input encoder (field / image inputs reduced to scores before the regressor).
_ENCODE = (_load_module("input_encoder_companion", _HERE / "input_encoder.py").encode
           if (_HERE / "input_encoder.py").exists() else None)


def load_model():
    """Load the trained regression model(s). No arguments (per harness contract)."""
    models = [reg.load_model(md) for (reg, md, _d) in _UNITS]
    return models if _STACK else models[0]


def predict(model, X):
    """Prediction in the ORIGINAL output space; pure JAX, differentiable w.r.t. X."""
    if _ENCODE is not None:
        X = _ENCODE(jnp.asarray(X))
    if not _STACK:
        reg, _md, decode = _UNITS[0]
        Y = reg.predict(model, X)
        return decode(Y) if decode is not None else Y
    outs = [decode(reg.predict(M, X)) for (reg, _md, decode), M in zip(_UNITS, model)]
    return jnp.stack(outs, axis=1)
