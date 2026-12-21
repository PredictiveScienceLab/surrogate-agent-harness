I'm working on the PDEBench 1D viscous Burgers benchmark (Takamoto et al., NeurIPS 2022). The simulator in `workspace/simulator.py` is a JAX finite-volume solver vendored directly from PDEBench's `data_gen_NLE/`. Calling `simulate(nu, seed, n_samples, ...)` returns a dict `{x, t, u}` where `u` has shape `(n_samples, n_t, n_x)`.

Use viscosity `nu=0.01` for this task. The default grid is `nx=1024` spatial cells, `t_final=2.0` with `dt_save=0.01`, giving 201 saved timesteps.

The benchmark task is: **given the first 10 timesteps of u(x, t), predict the next 190 timesteps**.

Can you:

1. Use the simulator to generate a training set (you decide how many samples you need). Generate whatever held-out validation data you need from the simulator to convince yourself the model is good — the harness grades on a fixed, sequestered test set you do not see, so your own validation is the only self-check you get. One call is one trajectory; a call to `simulate(..., n_samples=k)` uses `k` calls. Every call is appended to the call log (`sim_calls.jsonl` beside `simulator.py`, or `$SIM_CALL_LOG`), which is collected after the run; if you run the simulator on the cluster, copy that job's log back into `workspace/` as `sim_calls.<jobid>.jsonl`. There is no cap on the number of calls; the session time limit is the only budget.
2. Train a surrogate model of your choice that maps `u(x, t=0..9)` to `u(x, t=10..199)`.
3. The harness metric is **PDEBench's nRMSE** (Takamoto et al. 2022, `models/metrics.py:metric_func`), computed by `evaluation/field_metrics.py:pdebench_nrmse` (relative to the project root; call it on your own validation arrays rather than re-implementing it): for each (sample, time step) the spatial RMSE of the prediction divided by the spatial RMS of the target, `sqrt(mean_x (pred - target)^2) / sqrt(mean_x target^2)`, then the mean over samples and time steps. It is evaluated only on the prediction window `t=10..199` (the arrays you are graded on already cover just that window). This is not a global RMSE over the standard deviation of the targets (about twice as large on this problem) and not a per-sample relative L2 norm; a frame-wise normalisation makes the metric sensitive to late, decayed frames.

4. The sequestered test inputs have shape `(n_test, 10, 1024)` and the sequestered test outputs (ground truth for `t=10..199`, i.e. the 190 steps after the 10 given) have shape `(n_test, 190, 1024)`. Follow the harness artifact contract in the IMPORTANT block at the bottom of this prompt for saving your model and your own validation arrays (used only as a self-check). `predict` must not call the simulator, or the solver it contains, in any form.

Please report which method you chose, your training set size, and the nRMSE you achieved.

Compute environment: this machine is CPU-only and is shared with other runs, so keep heavy computation off it. The Purdue Gautschi cluster is available through the `cluster-slurm` skill (invoke it by name), which has a CPU profile (`gautschi-cpu`) and a GPU profile (`gautschi-gpu`, NVIDIA H100). How you use them is up to you. The harness evaluator runs `load_model()`/`predict()` on this machine, on CPU, from the files in `workspace/` at the end of the session.

