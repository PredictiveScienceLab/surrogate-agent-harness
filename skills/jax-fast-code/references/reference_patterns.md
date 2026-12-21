# Reference Patterns

Local reference code already contains several strong patterns worth preserving.

From `reference_code_1.py`:
- Persistent compilation cache is enabled early.
- `vmap` is used for batched losses.
- `lax.scan` is used for fixed-shape batching and chunk execution.
- Work is flattened to pay for one model pass rather than many small passes.
- Warm-up compilation is explicit and uses `block_until_ready()`.

Main improvement targets:
- Several scientific residuals build up repeated `grad` and `hessian` work that should be treated as a first-class optimization target.
- A jitted `make_step` currently does not donate buffers despite carrying large model and optimizer state.
- Python loops inside transformed code should be treated skeptically, especially when iterating over dynamic dictionaries or terms.

From `reference_code_2.py`:
- Scatter-style accumulation via `segment_sum` is a strong JAX-native pattern.
- Static arguments are called out in the camera intensity entrypoint.
- `vmap` is used to batch over camera inputs.

Main improvement targets:
- `scipy.io.loadmat` sits inside a jitted function and should move to host-side setup.
- Coefficient packing can be vectorized rather than built with a Python loop.
