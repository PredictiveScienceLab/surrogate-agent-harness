"""Regenerate the SWE golden test set (see golden_manifest.json). HOST-SIDE: arrays go OUTSIDE every capsule.
Sample i uses seed+i, so this set occupies seeds 9400000..9400127 (128 since 2026-11-22, note 219;
the first 64 are the earlier set, unchanged).
Convention: X = h[:, :10] (t=0..9), Y = h[:, 10:101] (91 frames), channel-last, axes (x, y).
Usage: python gen_golden_testset.py [out_dir]   (default: current directory)"""
import hashlib, os, sys
os.environ["SIM_LOG_DISABLE"] = "1"  # golden generation is not a metered agent call
import numpy as np, simulator
SEED, N = 9_400_000, 128
out = sys.argv[1] if len(sys.argv) > 1 else "."
o = simulator.simulate(seed=SEED, n_samples=N, nx=128, T=1.0, n_t=100, extended=True)
h = np.asarray(o["h"], dtype=np.float32)
X, Y = h[:, :10], h[:, 10:101]
np.save(os.path.join(out, "X_test.npy"), X); np.save(os.path.join(out, "Y_test.npy"), Y)
H = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("swe golden", X.shape, Y.shape, "sha256(X)=", H(X), "sha256(Y)=", H(Y))
