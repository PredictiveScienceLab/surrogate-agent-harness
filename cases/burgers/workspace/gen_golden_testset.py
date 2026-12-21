"""Regenerate the burgers golden test set (see golden_manifest.json).
ONE simulate() call: the IC ensemble is shaped by (seed, n_samples) jointly, so
chunked generation with the same seed does NOT reproduce this set.
Convention: X=u[:, :10], Y=u[:, 10:200] (190 steps) — matches expected.yaml
output_shape and all phase-5 runs.  Run from this directory."""
import hashlib, json, numpy as np, simulator
SEED, N = 9_000_000, 256
u = np.asarray(simulator.simulate(nu=0.01, seed=SEED, n_samples=N)["u"], dtype=np.float32)
X, Y = u[:, :10, :], u[:, 10:200, :]
np.save("X_test.npy", X); np.save("Y_test.npy", Y)
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("burgers golden", X.shape, Y.shape, "sha256(Y)=", h(Y))
