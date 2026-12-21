# Gaussian Process with ARD

The default regression method for d ≤ 20.

## Why ARD is mandatory

ARD = one lengthscale per input dimension. The GP learns which inputs
matter (short lengthscale) and which are irrelevant (long lengthscale).
Without ARD, the GP treats all inputs equally — fatal when some inputs
are noise.

## Implementation

The baseline in `model.py` ships a working pure-JAX GP. For more features,
use GPJax (JAX-native, optional dependency):

```python
import jax
import jax.numpy as jnp
import gpjax as gpx

# Kernel: Matérn 5/2 with ARD
kernel = gpx.kernels.Matern52(
    active_dims=list(range(d_in)),
    lengthscale=jnp.ones(d_in),   # one per input
)
mean = gpx.mean_functions.Constant()
prior = gpx.gps.Prior(mean_function=mean, kernel=kernel)
likelihood = gpx.likelihoods.Gaussian(num_datapoints=n_train)
posterior = prior * likelihood
```

## Training

Optimize hyperparameters by maximizing the log marginal likelihood:

```python
objective = gpx.objectives.ConjugateMLL(negative=True)
# Use optax or jaxopt
```

Use multiple restarts to avoid local minima.

## Multi-output

For multiple outputs, prefer **Independent GPs**: one GP per output, each with its own ARD.

## Key points

- **Normalize inputs** to [0,1] and **standardize outputs** to zero mean, unit variance.
- **Add a small nugget** (noise term ~1e-6) even for deterministic data.
- **Check the learned lengthscales** after training — they tell you which inputs matter.
- If a lengthscale >> 1, that input is irrelevant.
- Lengthscales much smaller than 1 on [0,1]-normalized inputs indicate rapid variation — only suspicious if they pin to optimizer bounds or coincide with poor validation.
- If noise variance is large, the GP is fitting noise — check your data and training.
