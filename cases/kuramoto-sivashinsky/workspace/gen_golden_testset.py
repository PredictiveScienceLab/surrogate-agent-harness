"""Regenerate the KS golden test set (see golden_manifest.json). HOST-SIDE: arrays go OUTSIDE every capsule.
Sample i uses seed+i, so this set occupies seeds 9500000..9500127.
Convention: X = u[:, :10] (frames 0..9), Y = u[:, 10:110] (100 frames, dt = 0.2), axes (sample, time, x), no channel axis
(graded with has_channel: false).  Float32 CPU output is the reference; a GPU regeneration differs at round-off level
and, the system being chaotic, can differ O(1) at late times: do NOT regenerate on another device and compare.
Usage: python gen_golden_testset.py [out_dir]   (default: current directory)"""
import hashlib, os, sys
os.environ["SIM_LOG_DISABLE"] = "1"  # golden generation is not a metered agent call
import numpy as np, simulator
SEED, N = 9_500_000, 128
out = sys.argv[1] if len(sys.argv) > 1 else "."
u = simulator.simulate(seed=SEED, n_samples=N, n_frames=110)["u"].astype(np.float32)
X, Y = u[:, :10], u[:, 10:110]
np.save(os.path.join(out, "X_test.npy"), X); np.save(os.path.join(out, "Y_test.npy"), Y)
H = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("ks golden", X.shape, Y.shape, "sha256(X)=", H(X), "sha256(Y)=", H(Y))
