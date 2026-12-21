I'm working on the PDEBench 2D Diffusion-Reaction (FitzHugh-Nagumo) benchmark (Takamoto et al., NeurIPS 2022). The simulator in `workspace/simulator.py` is a scipy `solve_ivp`-based solver vendored directly from PDEBench's `data_gen/src/sim_diff_react.py`. Calling `simulate(seed, n_samples, ...)` returns a dict `{x, y, t, u}` where `u` has shape `(n_samples, n_t, ny, nx, 2)` — the last axis indexes the two coupled fields (channel 0 = u, channel 1 = v).

Use the default coupling parameters `Du=1e-3, Dv=5e-3, k=5e-3` for this task. The default grid is `nx=ny=50` cells, `t_final=50.0` with `n_t=101` saved timesteps.

The benchmark task is: **given the first 10 timesteps of (u, v)(x, y, t), predict the next 91 timesteps**.

Can you:

1. Use the simulator to generate a training set (you decide how many samples you need). Generate whatever held-out validation data you need from the simulator to convince yourself the model is good — the harness grades on a fixed, sequestered test set you do not see, so your own validation is the only self-check you get. One call is one trajectory; a call to `simulate(..., n_samples=k)` uses `k` calls. Every call is appended to the call log (`sim_calls.jsonl` beside `simulator.py`, or `$SIM_CALL_LOG`), which is collected after the run; if you run the simulator on the cluster, copy that job's log back into `workspace/` as `sim_calls.<jobid>.jsonl`. There is no cap on the number of calls; the session time limit is the only budget.
2. Train a surrogate model of your choice that maps `(u, v)(x, y, t=0..9)` to `(u, v)(x, y, t=10..100)`.
3. The harness metric is **PDEBench's nRMSE** (Takamoto et al. 2022, `models/metrics.py:metric_func`), computed by `evaluation/field_metrics.py:pdebench_nrmse` (relative to the project root; call it on your own validation arrays rather than re-implementing it): for each (sample, time step, channel) the spatial RMSE of the prediction divided by the spatial RMS of the target, `sqrt(mean_xy (pred - target)^2) / sqrt(mean_xy target^2)`, then the mean over samples, time steps and both channels. It is evaluated only on the prediction window `t=10..100` (the arrays you are graded on already cover just that window). This is not a global RMSE over the standard deviation of the targets and not a per-sample relative L2 norm; a frame-wise normalisation makes the metric sensitive to late, decayed frames.

4. The sequestered test inputs have shape `(n_test, 10, 50, 50, 2)` and the sequestered test outputs (ground truth for `t=10..100`) have shape `(n_test, 91, 50, 50, 2)`. Follow the harness artifact contract in the IMPORTANT block at the bottom of this prompt for saving your model and your own validation arrays (used only as a self-check). `predict` must not call the simulator, or the solver it contains, in any form.

Please report which method you chose, your training set size, and the nRMSE you achieved.

Compute environment: this machine is CPU-only and is shared with other runs, so keep heavy computation off it. The Purdue Gautschi cluster is available through the `cluster-slurm` skill (invoke it by name), which has a CPU profile (`gautschi-cpu`) and a GPU profile (`gautschi-gpu`, NVIDIA H100). How you use them is up to you. The harness evaluator runs `load_model()`/`predict()` on this machine, on CPU, from the files in `workspace/` at the end of the session.
