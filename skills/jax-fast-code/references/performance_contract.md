# Performance Contract

Mission:
- Write JAX that is fast because the computation is shaped for XLA, not because it only imports JAX.

Priority order:
1. Preserve semantics.
2. Keep hot-path work inside XLA.
3. Reduce Python overhead and host/device transfers.
4. Stabilize compilation.
5. Measure before escalating complexity.

Hard rules:
- Write pure hot-path functions unless an advanced callback or side-effect mechanism is explicitly required.
- Put the outermost `jit` around the real hot code rather than around broad Python orchestration.
- Keep file I/O, config loading, logging, and host-only preprocessing out of transformed regions.
- Prefer fused array expressions and broadcasting before introducing additional transform layers.
- Use `vmap` for independent batch axes.
- Use `lax.scan`, `lax.fori_loop`, or `lax.while_loop` for recurrence or sequential dependence.
- Keep static shapes at compile boundaries and stable dtypes across repeated calls to hot functions.
- Use `static_argnums` or `static_argnames` only for truly static values.
- Avoid `.item()`, `.tolist()`, `float(...)`, `int(...)`, `numpy.asarray(...)`, or `device_get(...)` in hot paths unless synchronization is intentional.
- Treat every performance claim as untrusted until benchmarked with `block_until_ready()`.

Preferred patterns:
- One large batched call instead of many tiny model invocations.
- Hoisted transforms instead of repeated `jax.grad` or `jax.hessian` calls created deep inside the hot path.
- Buffer donation on step functions that update large state.
- Persistent compilation cache when the same program shapes are executed repeatedly.
- Precision choices that match the target hardware and tolerance budget.

Anti-patterns:
- Python `for` or `while` loops in jitted code when the work could be expressed with array ops or JAX control flow.
- Calling SciPy loaders or filesystem APIs inside `jit`.
- Timing JAX without synchronization.
- Recompiling because a "static" argument actually changes constantly.
- Escalating to Pallas before profiling shows idiomatic JAX is the bottleneck.
