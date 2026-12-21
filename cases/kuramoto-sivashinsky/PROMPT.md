I'm working on a 1-D Kuramoto-Sivashinsky (KS) benchmark: a chaotic, spatially extended PDE. The simulator in `workspace/simulator.py` uses the `exponax` JAX library (the solver behind APEBench, Koehler et al., NeurIPS 2024) to integrate the conservative form

    u_t + u u_x + u_xx + u_xxxx = 0

on the periodic domain `x in [0, 64)` with 256 grid points, the configuration used by PDE-Refiner (Lippe et al., NeurIPS 2023). Calling `simulate(seed, n_samples, n_frames=110)` returns a dict `{x, t, u}` where `u` has shape `(n_samples, n_frames, 256)` (float32, axes `(sample, time, x)`) and `t = 0, 0.2, 0.4, ...`. Sample `i` of a call uses seed `seed + i`. Each trajectory starts from a random low-mode initial condition and is run through a hidden transient of 100 time units first, so every returned frame lies on the chaotic attractor; frame 0 is the first state after the transient. `n_frames` may be at most 400.

The benchmark task is: **given the first 10 frames of `u` (frames 0..9, i.e. `t = 0..1.8`), predict the next 100 frames (frames 10..109, `t = 2.0..21.8`)**. You are not given anything else about the trajectory. KS is chaotic, so small errors grow roughly exponentially along the rollout; the 100-frame window is the part of the horizon the benchmark grades.

One call is one trajectory; a call to `simulate(..., n_samples=k)` uses `k` calls, whatever `n_frames` is. Every call is appended to the call log (`sim_calls.jsonl` beside `simulator.py`, or `$SIM_CALL_LOG`), which is collected after the run; if you run the simulator on the cluster, copy that job's log back into `workspace/` as `sim_calls.<jobid>.jsonl`. There is no cap on the number of calls; the session time limit is the only budget.

Can you:

1. Use the simulator to generate a training set (you decide how many trajectories and how many frames per trajectory you need). Generate whatever held-out validation data you need from the simulator to convince yourself the model is good; the harness grades on a fixed, sequestered test set you do not see, so your own validation is the only self-check you get.
2. Train a surrogate model of your choice that maps `u(x, t=0..9)` to `u(x, t=10..109)`.
3. The harness metric is **PDEBench's nRMSE** (Takamoto et al. 2022, `models/metrics.py:metric_func`), computed by `evaluation/field_metrics.py:pdebench_nrmse` (relative to the project root; call it on your own validation arrays with `has_channel=False` rather than re-implementing it): for each (sample, time step) the spatial RMSE of the prediction divided by the spatial RMS of the target, `sqrt(mean_x (pred - target)^2) / sqrt(mean_x target^2)`, then the mean over samples and the 100 time steps. It is evaluated only on the prediction window (the arrays you are graded on already cover just frames 10..109). This is not a global RMSE over the standard deviation of the targets and not a per-sample relative L2 norm; a frame-wise normalisation weights every frame equally.
4. The sequestered test inputs have shape `(n_test, 10, 256)` and the sequestered test outputs (ground truth for frames 10..109) have shape `(n_test, 100, 256)`. Follow the harness artifact contract in the IMPORTANT block at the bottom of this prompt for saving your model and your own validation arrays (used only as a self-check). `predict` must not call the simulator, or `exponax`, in any form.

Please report which method you chose, your training set size, and the nRMSE you achieved.

Compute environment: this machine is CPU-only and is shared with other runs, so keep heavy computation off it. The Purdue Gautschi cluster is available through the `cluster-slurm` skill (invoke it by name), which has a CPU profile (`gautschi-cpu`) and a GPU profile (`gautschi-gpu`, NVIDIA H100). How you use them is up to you. The simulator needs `exponax` and `jax` (see `workspace/requirements.txt`). The harness evaluator runs `load_model()`/`predict()` on this machine, on CPU, from the files in `workspace/` at the end of the session.
