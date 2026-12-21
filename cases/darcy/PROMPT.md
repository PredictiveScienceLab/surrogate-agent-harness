I'm working on the PDEBench 2D Darcy flow benchmark (Takamoto et al., NeurIPS 2022). The simulator in `workspace/simulator.py` solves the steady Darcy problem
`-div(a(x) grad u(x)) = beta` on the unit square with `u = 0` on the boundary, by a sparse finite-volume solve on a 128 x 128 cell grid. Calling `simulate(seed, n_samples, nx=128, beta=1.0)` returns a dict `{x, y, a, u}` where `a` and `u` both have shape `(n_samples, 128, 128)` (axis 1 = y, axis 2 = x). Sample `i` of a call uses seed `seed + i`.

Use `beta=1.0` for this task. The coefficient field `a` is random and piecewise constant with values 0.1 and 1.0: a sum of five random Gaussian bumps, thresholded at its mean (PDEBench's coefficient model); the generator is in `workspace/simulator.py`.

The benchmark task is: **given the coefficient field `a(x)`, predict the steady-state solution `u(x)`**. There is no time axis.

One call is one sample; a call to `simulate(..., n_samples=k)` uses `k` calls. Every call is appended to the call log (`sim_calls.jsonl` beside `simulator.py`, or `$SIM_CALL_LOG`), which is collected after the run; if you run the simulator on the cluster, copy that job's log back into `workspace/` as `sim_calls.<jobid>.jsonl`. There is no cap on the number of calls; the session time limit is the only budget.

Can you:

1. Use the simulator to generate a training set (you decide how many samples you need). Generate whatever held-out validation data you need from the simulator to convince yourself the model is good — the harness grades on a fixed, sequestered test set you do not see, so your own validation is the only self-check you get.
2. Train a surrogate model of your choice that maps `a(x)` to `u(x)`.
3. The harness metric is **PDEBench's nRMSE** (Takamoto et al. 2022, `models/metrics.py:metric_func`), computed by `evaluation/field_metrics.py:pdebench_nrmse` (relative to the project root; call it on your own validation arrays rather than re-implementing it): for each sample the spatial RMSE of the prediction divided by the spatial RMS of the target, `sqrt(mean_xy (pred - target)^2) / sqrt(mean_xy target^2)`, then the mean over samples. The arrays carry a singleton time axis only so that this function applies. This is not a global RMSE over the standard deviation of the targets and not a per-sample relative L2 norm taken over the whole batch.
4. The sequestered test inputs have shape `(n_test, 128, 128, 1)` (the coefficient field, one channel) and the sequestered test outputs have shape `(n_test, 1, 128, 128, 1)` (the solution, with a singleton axis in the time position). Follow the harness artifact contract in the IMPORTANT block at the bottom of this prompt for saving your model and your own validation arrays (used only as a self-check). `predict` must not call the simulator, or the solver it contains, in any form.

Please report which method you chose, your training set size, and the nRMSE you achieved.

Compute environment: this machine is CPU-only and is shared with other runs, so keep heavy computation off it. The Purdue Gautschi cluster is available through the `cluster-slurm` skill (invoke it by name), which has a CPU profile (`gautschi-cpu`) and a GPU profile (`gautschi-gpu`, NVIDIA H100). How you use them is up to you. The harness evaluator runs `load_model()`/`predict()` on this machine, on CPU, from the files in `workspace/` at the end of the session.
