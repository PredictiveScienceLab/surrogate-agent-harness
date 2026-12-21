"""Regenerate the beams2d golden test set (see golden_manifest.json).
Host-side only: the arrays are written OUTSIDE every capsule and the case tree
(pass the sequestered directory as argv[1]; the script refuses a path inside the repo).
Inputs come from input_distribution.sample_inputs(N, SEED); outputs from ONE
simulator.simulate() call. Single-process, single-thread: run with
OMP_NUM_THREADS=1. Run from this directory:  python gen_golden_testset.py <outdir>
X = [design.reshape(5000) (row-major, row 0 = top), load_col/100]  -> (N, 5001) float32
Y = log10(compliance)                -> (N,) float32
"""
import hashlib, json, os, sys
import numpy as np
import input_distribution, simulator

SEED, N = 9_100_000, 512
out = os.path.abspath(sys.argv[1])
repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if out.startswith(repo + os.sep):
    sys.exit("refusing to write golden arrays inside the repo: " + out)
os.makedirs(out, exist_ok=True)
os.chdir(out)  # the call log lands here, not in the workspace
design, col = input_distribution.sample_inputs(N, SEED)
X = np.concatenate([design.reshape(N, -1), (col / 100.0)[:, None]], 1).astype(np.float32)
Y = np.log10(simulator.simulate(design, col)["compliance"]).astype(np.float32)
np.save("X_test.npy", X); np.save("Y_test.npy", Y)
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print("beams2d golden", X.shape, Y.shape, "sha256(X)=", h(X), "sha256(Y)=", h(Y))
