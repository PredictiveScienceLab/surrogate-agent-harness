# Transformation Ladder

Choose the least complex tool that fits the dependency structure.

Canonical ladder:
- fused array ops / broadcasting -> `vmap` -> `scan` / `fori_loop` / `while_loop` -> `pjit` / `shard_map` -> Pallas

1. Fused array expressions
- Use for elementwise operations, reductions, masking, indexing, `einsum`, or simple batched linear algebra.
- This is the default starting point.

2. `vmap`
- Use when each example or axis slice is independent.
- Prefer `vmap` over Python loops for batched independent work.
- Do not force `vmap` onto truly sequential recurrences.

3. `lax.scan`, `lax.fori_loop`, `lax.while_loop`
- Use when each step depends on prior state.
- `scan` is the default sequential primitive when the trip count is known.
- `fori_loop` is appropriate for counted loops when only carry state matters.
- `while_loop` is for data-dependent stopping conditions.

4. Sharding-aware transforms
- Use `pjit`, `shard_map`, or explicit sharding only when multi-device scale is part of the workload.
- Preserve the same compiler-friendly principles: stable shapes, low transfer overhead, measured bottlenecks.

5. Pallas
- Use only after profiling shows an idiomatic JAX implementation is leaving performance on the table because the hotspot is kernel-shaped.
- Pallas is an escalation path, not the default answer.
