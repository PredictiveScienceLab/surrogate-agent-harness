"""A small Fourier Neural Operator: train, evaluate, export. JAX + optax, one file.

A working baseline for field-in / field-out problems on a regular grid (1-D or 2-D),
reading the collected-data layout written by `surrogate-modeling` (`run.py grow`):

    surrogate_data/data_{train,val,test}/X.npy, Y_<output>.npy, meta.json

    python fno.py train    --data surrogate_data --output u --out fno_run
    python fno.py evaluate --run fno_run
    python fno.py export   --run fno_run --to ..      # writes model.py + fno.py + fno_model/

It is a starting point, not a recipe: every choice below (history, rollout length,
width, modes, padding, loss) is a flag, and the file is short enough to edit. Read
references/methods/fno.md for when the defaults are wrong.

Array layouts. Each of X and Y (per sample, without the leading sample axis) is
described by a string of letters:  t = time (first),  s = one spatial axis (one or
two of them),  c = channel (last),  p = a vector of scalar parameters (X only).
    Burgers / KS      X (10, 1024)        "ts"     Y (190, 1024)        "ts"
    diffusion-react.  X (10, 50, 50, 2)   "tssc"   Y (91, 50, 50, 2)    "tssc"
    Darcy             X (128, 128, 1)     "ssc"    Y (1, 128, 128, 1)   "tssc"
The layouts are inferred from the shapes when only one reading is consistent;
otherwise pass --x-layout / --y-layout.

Two modes.
    rollout  X holds the first frames, Y the following ones, same channels. The network
             maps the last `history` frames to the next frame and is unrolled; training
             backpropagates through `--rollout-steps` unrolled steps.
    oneshot  One call maps the whole input to the whole output (static maps such as
             Darcy; short outputs; scalar-parameter inputs broadcast over the grid).

predict(model, X) takes X in the case's own layout at any grid resolution, returns Y
in the case's layout, is JAX-differentiable, and never calls a simulator.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

LAYOUTS_X = ("p", "s", "ss", "sc", "ssc", "ts", "tss", "tsc", "tssc")
LAYOUTS_Y = tuple(k for k in LAYOUTS_X if k != "p")


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------

def spatial_of(layout, shape):
    """Spatial shape of a per-sample `shape` read with `layout` (None for 'p')."""
    if layout == "p":
        return None
    i = layout.index("s")
    return tuple(int(k) for k in shape[i:i + layout.count("s")])


def infer_layouts(xshape, yshape, x_layout=None, y_layout=None):
    """Pick (x_layout, y_layout) for per-sample shapes; raise when not unique."""
    xs = [x_layout] if x_layout else [k for k in LAYOUTS_X if len(k) == len(xshape)]
    ys = [y_layout] if y_layout else [k for k in LAYOUTS_Y if len(k) == len(yshape)]
    for k, opts, shape, name in ((x_layout, LAYOUTS_X, xshape, "x"), (y_layout, LAYOUTS_Y, yshape, "y")):
        if k and (k not in opts or len(k) != len(shape)):
            raise ValueError(f"--{name}-layout {k!r} does not fit a per-sample shape {tuple(shape)}; "
                             f"choose from {[o for o in opts if len(o) == len(shape)]}")
    ok = [(a, b) for a in xs for b in ys if a == "p" or spatial_of(a, xshape) == spatial_of(b, yshape)]
    if not x_layout and len({a for a, _ in ok}) > 1:      # a scalar-parameter reading only as a last resort
        ok = [(a, b) for a, b in ok if a != "p"] or ok
    if len(ok) != 1:
        raise ValueError(f"cannot tell the array layout from shapes X{tuple(xshape)} Y{tuple(yshape)}: "
                         f"{'no' if not ok else 'more than one'} consistent reading {ok}. "
                         "Pass --x-layout and --y-layout (letters t, s, c, p; see fno.py --help).")
    return ok[0]


def to_canonical(arr, layout, xp=np):
    """(n, *per-sample) -> (n, T, *S, C); T = 1 without 't', C = 1 without 'c'."""
    if "t" not in layout:
        arr = xp.expand_dims(arr, 1)
    if "c" not in layout:
        arr = xp.expand_dims(arr, -1)
    return arr


def from_canonical(arr, layout):
    if "c" not in layout:
        arr = arr[..., 0]
    if "t" not in layout:
        arr = arr[:, 0]
    return arr


# ---------------------------------------------------------------------------
# Network (pure functions over a dict of arrays)
# ---------------------------------------------------------------------------

def init_params(key, cin, cout, cfg):
    import jax
    D, w, m, depth = cfg["dims"], cfg["width"], cfg["modes"], cfg["depth"]
    ks = iter(jax.random.split(key, 4 * depth + 8))

    def dense(i, o):
        lim = math.sqrt(1.0 / i)
        return {"w": jax.random.uniform(next(ks), (i, o), minval=-lim, maxval=lim),
                "b": jax.random.uniform(next(ks), (o,), minval=-lim, maxval=lim)}

    sshape = (1, w, w, m) if D == 1 else (2, w, w, m, m)
    blocks = []
    for _ in range(depth):
        blocks.append({"wr": jax.random.uniform(next(ks), sshape) / (w * w),
                       "wi": jax.random.uniform(next(ks), sshape) / (w * w),
                       "lin": dense(w, w)})
    return {"lift": dense(cin + D, w), "blocks": blocks,
            "proj1": dense(w, cfg["proj"]), "proj2": dense(cfg["proj"], cout)}


def _spectral(p, x, D):
    """Fourier layer on one sample x (*S, width): FFT, keep the low modes, learned weights, inverse FFT."""
    import jax.numpy as jnp
    w = p["wr"] + 1j * p["wi"]
    S = x.shape[:D]
    if D == 1:
        xf = jnp.fft.rfft(x, axis=0, norm="forward")
        m = min(w.shape[-1], xf.shape[0])
        of = jnp.zeros((xf.shape[0], w.shape[2]), xf.dtype)
        of = of.at[:m].set(jnp.einsum("xi,iox->xo", xf[:m], w[0, :, :, :m]))
        return jnp.fft.irfft(of, n=S[0], axis=0, norm="forward")
    xf = jnp.fft.rfft2(x, axes=(0, 1), norm="forward")
    m1, m2 = min(w.shape[-2], S[0] // 2), min(w.shape[-1], xf.shape[1])
    of = jnp.zeros((S[0], xf.shape[1], w.shape[2]), xf.dtype)
    of = of.at[:m1, :m2].set(jnp.einsum("xyi,ioxy->xyo", xf[:m1, :m2], w[0, :, :, :m1, :m2]))
    # negative frequencies -m1..-1: the weight block is indexed from its end, so a weight keeps
    # its frequency when the grid (and with it m1) changes between training and prediction
    M = w.shape[-2]
    of = of.at[-m1:, :m2].set(jnp.einsum("xyi,ioxy->xyo", xf[-m1:, :m2], w[1, :, :, M - m1:, :m2]))
    return jnp.fft.irfft2(of, s=S, axes=(0, 1), norm="forward")


def apply_net(params, a, cfg):
    """One sample a (*S, cin) -> (*S, cout). Grid coordinates are appended as channels."""
    import jax
    import jax.numpy as jnp
    D = cfg["dims"]
    S = a.shape[:D]
    grids = jnp.meshgrid(*[jnp.arange(n, dtype=a.dtype) / n for n in S], indexing="ij")
    x = jnp.concatenate([a] + [g[..., None] for g in grids], axis=-1)
    x = x @ params["lift"]["w"] + params["lift"]["b"]
    pads = [int(math.ceil(cfg["pad_frac"] * n)) for n in S]
    if any(pads):                                   # non-periodic data: pad, transform, crop
        x = jnp.pad(x, [(0, k) for k in pads] + [(0, 0)])
    last = len(params["blocks"]) - 1
    for i, blk in enumerate(params["blocks"]):
        x = _spectral(blk, x, D) + x @ blk["lin"]["w"] + blk["lin"]["b"]
        if i < last:
            x = jax.nn.gelu(x)
    if any(pads):
        x = x[tuple(slice(0, n) for n in S)]
    x = jax.nn.gelu(x @ params["proj1"]["w"] + params["proj1"]["b"])
    return x @ params["proj2"]["w"] + params["proj2"]["b"]


def _frames_to_channels(x):
    """(T, *S, C) -> (*S, T*C)"""
    import jax.numpy as jnp
    x = jnp.moveaxis(x, 0, -2)
    return x.reshape(x.shape[:-2] + (x.shape[-2] * x.shape[-1],))


def rollout_one(params, window, steps, cfg):
    """Unroll one sample. window (h, *S, C) normalized -> (steps, *S, C) normalized."""
    import jax
    import jax.numpy as jnp

    def step(win, _):
        nxt = apply_net(params, _frames_to_channels(win), cfg)
        return jnp.concatenate([win[1:], nxt[None]], axis=0), nxt

    return jax.lax.scan(step, window, None, length=steps)[1]


def forward_canonical(params, xc, cfg, steps=None):
    """One sample, canonical and physical units. xc (T_in, *S, Cx) or (d,) -> (T_out, *S, Cy)."""
    import jax.numpy as jnp
    st = {k: jnp.asarray(v, jnp.float32) for k, v in cfg["stats"].items()}
    xn = (xc - st["x_mean"]) / st["x_std"]
    if cfg["mode"] == "rollout":
        y = rollout_one(params, xn[-cfg["history"]:], steps or cfg["t_out"], cfg)
    else:
        if cfg["x_layout"] == "p":
            a = jnp.broadcast_to(xn, tuple(cfg["spatial"]) + xn.shape)
        else:
            a = _frames_to_channels(xn)
        y = apply_net(params, a, cfg)
        y = jnp.moveaxis(y.reshape(y.shape[:-1] + (cfg["t_out"], cfg["c_out"])), -2, 0)
    return y * st["y_std"] + st["y_mean"]


# ---------------------------------------------------------------------------
# Model object: what load_model() returns and predict() takes
# ---------------------------------------------------------------------------

def _flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}{k}/"))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            out.update(_flatten(v, f"{prefix}{i}/"))
    else:
        out[prefix[:-1]] = np.asarray(tree)
    return out


def _unflatten(flat):
    import jax.numpy as jnp
    tree = {}
    for key, v in flat.items():
        parts, node = key.split("/"), tree
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = jnp.asarray(v)
    tree["blocks"] = [tree["blocks"][str(i)] for i in range(len(tree["blocks"]))]
    return tree


def save_model(params, cfg, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "params.npz", **_flatten(params))
    # the stored grid is the full one: a parameter-vector input is broadcast onto it at predict time
    (path / "config.json").write_text(json.dumps(dict(cfg, spatial=cfg.get("spatial_full", cfg["spatial"])), indent=2))


def load_model(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    with np.load(path / "params.npz") as z:
        params = _unflatten({k: z[k] for k in z.files})
    return {"params": params, "cfg": cfg}


def predict(model, X):
    """X (n, *per-sample) in the case's layout -> Y (n, *per-sample) in the case's layout."""
    import jax
    import jax.numpy as jnp
    cfg = model["cfg"]
    xc = jnp.asarray(X, jnp.float32)
    if cfg["x_layout"] != "p":
        xc = to_canonical(xc, cfg["x_layout"], jnp)
    yc = jax.lax.map(lambda x: forward_canonical(model["params"], x, cfg), xc,
                     batch_size=min(int(cfg.get("predict_batch", 16)), max(int(xc.shape[0]), 1)))
    return from_canonical(yc, cfg["y_layout"])


def single_step_predict(model, X, Y):
    """Teacher-forced one-step predictions, same shape as Y (rollout mode). For no_eval.py."""
    import jax
    import jax.numpy as jnp
    cfg = model["cfg"]
    if cfg["mode"] != "rollout":
        raise ValueError("single_step_predict needs a rollout model")
    h, st = cfg["history"], {k: jnp.asarray(v, jnp.float32) for k, v in cfg["stats"].items()}
    xc = to_canonical(jnp.asarray(X, jnp.float32), cfg["x_layout"], jnp)
    yc = to_canonical(jnp.asarray(Y, jnp.float32), cfg["y_layout"], jnp)
    traj = (jnp.concatenate([xc, yc], axis=1) - st["x_mean"]) / st["x_std"]
    t_in = xc.shape[1]

    def one(tr):
        wins = jnp.stack([tr[t_in - h + t: t_in + t] for t in range(yc.shape[1])])
        return jax.vmap(lambda w: apply_net(model["params"], _frames_to_channels(w), cfg))(wins)

    out = jax.lax.map(one, traj, batch_size=min(8, int(traj.shape[0])))
    return from_canonical(out * st["y_std"] + st["y_mean"], cfg["y_layout"])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _load(path, layout, stride):
    arr = np.load(path, mmap_mode="r")
    if stride > 1 and layout != "p":
        i = 1 + layout.index("s")
        sl = [slice(None)] * arr.ndim
        for k in range(layout.count("s")):
            sl[i + k] = slice(None, None, stride)
        arr = arr[tuple(sl)]
    return np.asarray(arr, dtype=np.float32)


def load_split(data, split, output, x_layout, y_layout, stride=1):
    d = Path(data) / f"data_{split}"
    X = _load(d / "X.npy", x_layout, stride)
    Y = _load(d / f"Y_{output}.npy", y_layout, stride)
    xc = X if x_layout == "p" else to_canonical(X, x_layout)
    return xc, to_canonical(Y, y_layout)


def nrmse(pred, true):
    """Global: ||pred - true|| / ||true||. The case's own metric decides pass or fail, not this."""
    return float(np.sqrt(((pred - true) ** 2).sum() / max((true ** 2).sum(), 1e-300)))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(a):
    import jax
    import jax.numpy as jnp
    import optax

    data, out = Path(a.data), Path(a.out)
    meta = json.loads((data / "data_train" / "meta.json").read_text())
    output = a.output or next(iter(meta["outputs"]))
    xs = np.load(data / "data_train" / "X.npy", mmap_mode="r").shape[1:]
    ys = np.load(data / "data_train" / f"Y_{output}.npy", mmap_mode="r").shape[1:]
    x_layout, y_layout = infer_layouts(xs, ys, a.x_layout, a.y_layout)
    Xtr, Ytr = load_split(data, "train", output, x_layout, y_layout, a.stride)
    Xva, Yva = load_split(data, "val", output, x_layout, y_layout, a.stride)
    Xva, Yva = Xva[:a.val_max], Yva[:a.val_max]
    S, D = tuple(Ytr.shape[2:-1]), Ytr.ndim - 3
    t_out, c_out = Ytr.shape[1], Ytr.shape[-1]

    can_roll = x_layout != "p" and "t" in x_layout and "t" in y_layout and Xtr.shape[-1] == c_out
    mode = a.mode if a.mode != "auto" else ("rollout" if can_roll and t_out > 1 else "oneshot")
    if mode == "rollout" and not can_roll:
        raise SystemExit("ERROR: rollout mode needs X and Y that both have a time axis and the same "
                         f"channels (layouts {x_layout!r}, {y_layout!r}). Use --mode oneshot.")
    axes = tuple(range(Ytr.ndim - 1))
    if mode == "rollout":
        t_in = Xtr.shape[1]
        history = min(a.history or t_in, t_in)
        k = max(1, min(a.rollout_steps, t_out))
        traj = np.concatenate([Xtr, Ytr], axis=1)                # (n, t_in + t_out, *S, C)
        mean, std = traj.mean(axis=axes), traj.std(axis=axes) + 1e-8
        stats = {"x_mean": mean, "x_std": std, "y_mean": mean, "y_std": std}
        cin, cout = history * c_out, c_out
    else:
        history, k, traj = 0, 0, None
        xa = (0,) if x_layout == "p" else tuple(range(Xtr.ndim - 1))
        stats = {"x_mean": Xtr.mean(axis=xa), "x_std": Xtr.std(axis=xa) + 1e-8,
                 "y_mean": Ytr.mean(axis=axes), "y_std": Ytr.std(axis=axes) + 1e-8}
        cin = Xtr.shape[-1] if x_layout == "p" else Xtr.shape[1] * Xtr.shape[-1]
        cout = t_out * c_out
    modes = min(a.modes, min(S) // 2)
    if modes < a.modes:
        print(f"NOTE: --modes {a.modes} is more than the training grid {S} resolves; using {modes}. "
              "Modes the training grid cannot see would stay at their random start and still act at full resolution.")
    cfg = {"kind": "fno", "dims": D, "mode": mode, "x_layout": x_layout, "y_layout": y_layout,
           "history": history, "t_out": int(t_out), "c_out": int(c_out), "spatial": [int(s) for s in S],
           "spatial_full": [int(n) for n, c in zip(ys, y_layout) if c == "s"],
           "width": a.width, "modes": modes, "depth": a.depth, "proj": a.proj, "pad_frac": a.pad_frac,
           "stride": a.stride, "predict_batch": a.predict_batch, "output": output,
           "data": str(data.resolve()), "stats": {k_: np.asarray(v, np.float32).tolist() for k_, v in stats.items()}}
    print(f"FNO {D}-D, mode={mode}, layouts X {x_layout!r} Y {y_layout!r}, grid {S}"
          + (f" (stride {a.stride})" if a.stride > 1 else "")
          + (f", history {history}, {k} unrolled steps in the loss, {t_out} at prediction" if mode == "rollout" else "")
          + f"; {len(Ytr)} train / {len(Yva)} val; width {a.width}, modes {modes}, depth {a.depth}")

    params = init_params(jax.random.PRNGKey(a.seed), cin, cout, cfg)
    n = len(Ytr)
    if mode == "rollout":
        n_start = traj.shape[1] - history - k + 1
        wpt = a.windows_per_traj or max(1, min(8, n_start))
        n_items = n * wpt
    else:
        n_items = n
    steps_per_epoch = max(1, n_items // a.batch)
    total = steps_per_epoch * a.epochs
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, max(1, total // 20), total, a.lr * 1e-2)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=a.weight_decay))
    opt_state = opt.init(params)
    js = {k_: jnp.asarray(v, jnp.float32) for k_, v in stats.items()}

    def rel_l2(p, t):
        ax = tuple(range(1, p.ndim))
        return jnp.mean(jnp.sqrt(jnp.sum((p - t) ** 2, axis=ax) / (jnp.sum(t ** 2, axis=ax) + 1e-8)))

    if mode == "rollout":
        def loss_fn(p, win):                                     # win (B, history + k, *S, C), physical
            w = (win - js["x_mean"]) / js["x_std"]
            pred = jax.vmap(lambda x: rollout_one(p, x[:history], k, cfg))(w)
            return rel_l2(pred, w[:, history:])
    else:
        def loss_fn(p, xb, yb):
            pred = jax.vmap(lambda x: forward_canonical(p, x, cfg))(xb)
            return rel_l2((pred - js["y_mean"]) / js["y_std"], (yb - js["y_mean"]) / js["y_std"])

    @jax.jit
    def step(p, s, *batch):
        loss, g = jax.value_and_grad(loss_fn)(p, *batch)
        up, s = opt.update(g, s, p)
        return optax.apply_updates(p, up), s, loss

    val_fn = jax.jit(lambda p, x: jax.lax.map(lambda v: forward_canonical(p, v, cfg), x,
                                              batch_size=min(a.predict_batch, max(len(Xva), 1))))

    rng = np.random.default_rng(a.seed)
    best, best_params, since, history_log, t0 = np.inf, params, 0, [], time.time()
    stop = None
    for ep in range(1, a.epochs + 1):
        losses = []
        if mode == "rollout":
            ti = np.repeat(np.arange(n), wpt)
            t0s = rng.integers(0, n_start, size=len(ti))
            order = rng.permutation(len(ti))
            for b in range(steps_per_epoch):
                idx = order[b * a.batch:(b + 1) * a.batch]
                win = np.stack([traj[i, s:s + history + k] for i, s in zip(ti[idx], t0s[idx])])
                params, opt_state, loss = step(params, opt_state, jnp.asarray(win))
                losses.append(float(loss))
        else:
            order = rng.permutation(n)
            for b in range(steps_per_epoch):
                idx = np.sort(order[b * a.batch:(b + 1) * a.batch])
                params, opt_state, loss = step(params, opt_state, jnp.asarray(Xtr[idx]), jnp.asarray(Ytr[idx]))
                losses.append(float(loss))
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0, 1)}
        if not np.isfinite(row["train_loss"]):
            stop = "training loss is not finite"
        if ep % a.eval_every == 0 or ep == a.epochs or stop:
            v = nrmse(np.asarray(val_fn(params, jnp.asarray(Xva))), Yva) if len(Yva) else row["train_loss"]
            row["val_nrmse"] = v
            if np.isfinite(v) and v < best:
                best, best_params, since = v, params, 0
                save_model(best_params, cfg, out / "model")
            else:
                since += a.eval_every
            print(f"  epoch {ep:4d}  train loss {row['train_loss']:.4f}  val nRMSE {v:.4f}  "
                  f"best {best:.4f}  {row['seconds']:.0f}s", flush=True)
        history_log.append(row)
        if stop is None and since >= a.patience:
            stop = f"no improvement on validation for {since} epochs"
        if stop is None and a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            stop = f"--max-minutes {a.max_minutes} reached"
        if stop:
            print(f"  stopped: {stop}")
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / "loss_history.json").write_text(json.dumps([r["train_loss"] for r in history_log]))   # read by no_eval.py
    (out / "train_log.json").write_text(json.dumps(history_log, indent=2))
    info = {"best_val_nrmse": None if not np.isfinite(best) else best, "epochs_run": len(history_log),
            "stopped": stop or "all epochs run", "seconds": round(time.time() - t0, 1),
            "n_train": int(n), "n_params": int(sum(v.size for v in _flatten(best_params).values())),
            "args": {k_: v for k_, v in vars(a).items() if k_ != "fn"}}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    if not np.isfinite(best):
        print("ERROR: no finite validation score; nothing usable was saved.")
        return 1
    print(f"Best validation nRMSE {best:.4f} (global, at the training grid). Model in {out / 'model'}.")
    print(f"Next: python fno.py evaluate --run {out}    then    python fno.py export --run {out} --to <dir of model.py>")
    return 0


def evaluate(a):
    import jax.numpy as jnp
    run = Path(a.run)
    model = load_model(run / "model")
    cfg = model["cfg"]
    d = Path(a.data or cfg["data"]) / f"data_{a.split}"
    X, Y = np.load(d / "X.npy", mmap_mode="r"), np.load(d / f"Y_{cfg['output']}.npy", mmap_mode="r")
    n = len(X) if a.max_samples is None else min(a.max_samples, len(X))
    pred = np.concatenate([np.asarray(predict(model, jnp.asarray(X[i:i + 64]))) for i in range(0, n, 64)])
    true = np.asarray(Y[:n], np.float32)
    if pred.shape != true.shape:
        print(f"ERROR: predict returned {pred.shape}, the data has {true.shape}.")
        return 1
    per = np.sqrt(((pred - true) ** 2).reshape(n, -1).sum(1) / np.maximum((true ** 2).reshape(n, -1).sum(1), 1e-300))
    res = {"split": a.split, "n": int(n), "nrmse_global": nrmse(pred, true),
           "rel_l2_mean": float(per.mean()), "rel_l2_max": float(per.max()), "grid": "full (as collected)"}
    (run / f"eval_{a.split}.json").write_text(json.dumps(res, indent=2))
    print(f"{a.split}: n={n}  global nRMSE {res['nrmse_global']:.4f}  "
          f"per-sample relative L2 mean {res['rel_l2_mean']:.4f} max {res['rel_l2_max']:.4f}")
    print("These are generic error measures at the full collected grid. The case's own metric decides.")
    return 0


MODEL_PY = '''"""Surrogate entry point written by `fno.py export`. A trained FNO; no simulator is called."""
from pathlib import Path

import fno

HERE = Path(__file__).resolve().parent


def load_model():
    return fno.load_model(HERE / "fno_model")


def predict(model, X):
    return fno.predict(model, X)


def single_step_predict(model, X, Y):
    return fno.single_step_predict(model, X, Y)
'''


def export(a):
    run, to = Path(a.run), Path(a.to)
    if not (run / "model" / "params.npz").exists():
        print(f"ERROR: no trained model in {run}/model. Run `fno.py train` first.")
        return 1
    to.mkdir(parents=True, exist_ok=True)
    if (to / "fno_model").exists():
        shutil.rmtree(to / "fno_model")
    shutil.copytree(run / "model", to / "fno_model")
    if Path(__file__).resolve() != (to / "fno.py").resolve():
        shutil.copy(Path(__file__).resolve(), to / "fno.py")
    (to / "model.py").write_text(MODEL_PY)
    if (run / "loss_history.json").exists():
        shutil.copy(run / "loss_history.json", to / "loss_history.json")
    cfg = json.loads((run / "model" / "config.json").read_text())
    msg = f"Wrote {to / 'model.py'}, {to / 'fno.py'}, {to / 'fno_model'}/."
    test = Path(cfg["data"]) / "data_test"
    if not a.no_test_arrays and (test / "X.npy").exists():
        shutil.copy(test / "X.npy", to / "X_test.npy")
        shutil.copy(test / f"Y_{cfg['output']}.npy", to / "Y_test.npy")
        msg += " Copied the test split to X_test.npy / Y_test.npy."
    print(msg)
    print("Check it loads on its own: python -c \"import model, numpy as np; m = model.load_model(); "
          "print(model.predict(m, np.load('X_test.npy')[:2]).shape)\"")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Small FNO: train, evaluate, export.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="surrogate_data", help="collected-data directory")
    t.add_argument("--output", default=None, help="output name (Y_<output>.npy); default: the first in meta.json")
    t.add_argument("--out", default="fno_run")
    t.add_argument("--x-layout", default=None, choices=LAYOUTS_X)
    t.add_argument("--y-layout", default=None, choices=LAYOUTS_Y)
    t.add_argument("--mode", default="auto", choices=("auto", "rollout", "oneshot"))
    t.add_argument("--history", type=int, default=None, help="rollout: input frames per step (default: all of X)")
    t.add_argument("--rollout-steps", type=int, default=5,
                   help="rollout: unrolled steps in the training loss (default 5; raise for long or unstable rollouts)")
    t.add_argument("--windows-per-traj", type=int, default=None, help="rollout: training windows per trajectory per epoch")
    t.add_argument("--width", type=int, default=64)
    t.add_argument("--modes", type=int, default=12, help="Fourier modes kept per spatial axis")
    t.add_argument("--depth", type=int, default=4)
    t.add_argument("--proj", type=int, default=128)
    t.add_argument("--pad-frac", type=float, default=0.0,
                   help="zero-pad each spatial axis by this fraction before the Fourier layers; "
                        "0 for periodic data, about 0.1 for non-periodic boundaries")
    t.add_argument("--stride", type=int, default=1,
                   help="train on every stride-th grid point (prediction is still at the full grid)")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=20)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--eval-every", type=int, default=5)
    t.add_argument("--patience", type=int, default=30, help="stop after this many epochs without a better validation score")
    t.add_argument("--val-max", type=int, default=64, help="validation samples used during training")
    t.add_argument("--predict-batch", type=int, default=16, help="samples per device batch inside predict()")
    t.add_argument("--max-minutes", type=float, default=None, help="stop training after this long and keep the best model")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=train)
    e = sub.add_parser("evaluate")
    e.add_argument("--run", default="fno_run")
    e.add_argument("--data", default=None, help="default: the directory the model was trained on")
    e.add_argument("--split", default="test", choices=("train", "val", "test"))
    e.add_argument("--max-samples", type=int, default=None)
    e.set_defaults(fn=evaluate)
    x = sub.add_parser("export")
    x.add_argument("--run", default="fno_run")
    x.add_argument("--to", required=True, help="directory that will hold model.py (the case's workspace directory)")
    x.add_argument("--no-test-arrays", action="store_true", help="do not copy the test split beside model.py")
    x.set_defaults(fn=export)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except ValueError as err:
        print(f"ERROR: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
