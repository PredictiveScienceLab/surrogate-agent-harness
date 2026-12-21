"""Input sampling distribution (the SAME distribution the golden test inputs are drawn from) for the Beams2D pilot (and the golden set).

Design: smooth Gaussian random field -> thresholded at a random volume fraction
-> sigmoid with random sharpness (crisp to grey) -> floor at X_MIN. Load column
uniform over the 101 top-edge nodes. NOT the optimiser's iterates (those cost ~20 s
per design); a random design is a legitimate point of the forward map.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

NELY, NELX = 50, 100
X_MIN = 0.1


def sample_inputs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    designs = np.empty((n, NELY, NELX))
    cols = rng.integers(0, NELX + 1, size=n)
    for i in range(n):
        ell = np.exp(rng.uniform(np.log(2.0), np.log(10.0)))
        g = gaussian_filter(rng.standard_normal((NELY, NELX)), ell, mode="reflect")
        g = (g - g.mean()) / g.std()
        vf = rng.uniform(0.25, 0.60)
        thr = np.quantile(g, 1.0 - vf)
        w = np.exp(rng.uniform(np.log(0.05), np.log(1.0)))
        x = 1.0 / (1.0 + np.exp(-(g - thr) / w))
        designs[i] = X_MIN + (1.0 - X_MIN) * x
    return designs, cols
