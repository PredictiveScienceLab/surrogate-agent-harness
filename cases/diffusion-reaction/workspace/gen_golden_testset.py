"""Regenerate the diffreact golden test set (see golden_manifest.json).
Sample i uses seed+i, so this set occupies seeds 9100000..9100127.
Convention: X=u[:, :10], Y=u[:, 10:101] (91 steps).  Run from this directory."""
import hashlib, json, numpy as np, simulator
SEED, N = 9_100_000, 128
u = np.asarray(simulator.simulate(Du=1e-3, Dv=5e-3, k=5e-3, seed=SEED, n_samples=N)["u"], dtype=np.float32)
X, Y = u[:, :10], u[:, 10:101]
np.save("X_test.npy", X); np.save("Y_test.npy", Y)
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("diffreact golden", X.shape, Y.shape, "sha256(Y)=", h(Y))
