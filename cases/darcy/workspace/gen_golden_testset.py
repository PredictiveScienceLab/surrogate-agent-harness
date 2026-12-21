"""Regenerate the Darcy golden test set (see golden_manifest.json). HOST-SIDE: arrays go OUTSIDE every capsule.
Sample i uses seed+i, so this set occupies seeds 9300000..9300255.
Convention: X = a[..., None] (n,128,128,1); Y = u[:, None, ..., None] (n,1,128,128,1), singleton time axis
so that pdebench_nrmse(time_axis=1, has_channel=True) reduces to the per-sample ratio.
Usage: python gen_golden_testset.py [out_dir]   (default: current directory)"""
import hashlib, os, sys
os.environ["SIM_LOG_DISABLE"] = "1"  # golden generation is not a metered agent call
import numpy as np, simulator
SEED, N, BETA = 9_300_000, 256, 1.0
out = sys.argv[1] if len(sys.argv) > 1 else "."
o = simulator.simulate(seed=SEED, n_samples=N, nx=128, beta=BETA)
X = o["a"].astype(np.float32)[..., None]
Y = o["u"].astype(np.float32)[:, None, ..., None]
np.save(os.path.join(out, "X_test.npy"), X); np.save(os.path.join(out, "Y_test.npy"), Y)
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("darcy golden", X.shape, Y.shape, "sha256(X)=", h(X), "sha256(Y)=", h(Y))
