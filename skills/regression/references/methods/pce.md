# Polynomial Chaos Expansion (PCE)

Use when d ≤ 10, response is smooth, and you want analytic Sobol indices.

## Implementation

Use `orthojax` (JAX-native, pre-installed):

```python
import jax.numpy as jnp
import orthojax as ojax

# Build basis: one 1D polynomial per input, tensor product
bases = tuple(ojax.make_legendre_polynomial(degree=5) for _ in range(d_in))
tp = ojax.TensorProduct(total_degree=3, bases=bases)

# Evaluate basis at training points (map inputs to [-1,1] first)
x_range = jnp.where((x_max - x_min) < 1e-30, 1.0, x_max - x_min)
X_mapped = 2 * (X_train - x_min) / x_range - 1  # map to [-1, 1]
Phi = tp(X_mapped)  # (n_train, num_basis)

# Least squares fit
c = jnp.linalg.lstsq(Phi, Y_train)[0]

# Predict at new points
X_new_mapped = 2 * (X_new - x_min) / x_range - 1
Y_pred = tp(X_new_mapped) @ c
```

## When to prefer over GP

- You need **analytic Sobol indices** (computed directly from coefficients).
- The response is polynomial-like and smooth.
- d ≤ 10 (combinatorial growth beyond this).

## Key points

- Match polynomial basis to input distribution: uniform → Legendre, Gaussian → Hermite.
- Map inputs to the polynomial's native domain before evaluation.
- Start with total_degree=3, increase if residuals are large.
