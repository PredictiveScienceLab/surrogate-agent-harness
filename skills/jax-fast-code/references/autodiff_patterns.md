# Autodiff Patterns

Fast scientific JAX often fails on autodiff structure, not on array syntax.

Guidelines:
- Hoist transformed functions out of inner loops when possible.
- Prefer Jacobian- or JVP-based formulations over repeated scalar `grad` calls when the output structure supports it.
- Avoid full Hessians when only a diagonal, trace, Laplacian, or directional second derivative is needed.
- If a residual is evaluated over many points, inspect whether the transform should be applied outside the batch rather than rebuilt or repeated per point.

When to be suspicious:
- A function contains several `jax.grad` calls plus one or more `jax.hessian` calls.
- The same scalar field is differentiated independently for multiple components.
- A vmapped residual computes a full Hessian for every point.

Typical fixes:
- Re-express the residual in terms of Jacobians or structured derivatives.
- Share intermediate derivative information across components.
- Benchmark alternatives rather than assuming the more "mathematical" form is faster.
