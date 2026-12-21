---
schema_version: 1
kind: skill
id: jax-fast-code
name: jax-fast-code
description: Write, port, review, benchmark, and optimize JAX under a strict performance-first contract (jit placement, vmap, dtype/layout, profiling, sharding). Use when you are hand-writing JAX yourself — bridging a gap the other skills don't cover, a custom model or kernel — or when existing JAX code is too slow.
summary: Write, port, review, benchmark, and optimize JAX code with a strict performance-first contract.
role: leaf
---

# JAX Hyperdrive

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

Use this skill when performance is part of the request, not just correctness.

Natural-language trigger examples:

- "Write this in JAX."
- "Port this NumPy loop to fast JAX."
- "Make this JAX code much faster."
- "Review this JAX training step for performance."
- "Benchmark this JAX function correctly."
- "Replace these Python loops with the right JAX transform."
- "Make this PDE residual faster in JAX."
- "Optimize this JAX code for GPU."

## Default stance

Treat fast JAX as compiler engineering, not API translation.

- Keep hot-path work inside XLA.
- Prefer fused array expressions before adding more transforms.
- Use `vmap` only for independent batch axes.
- Use `lax.scan`, `lax.fori_loop`, or `lax.while_loop` for true recurrence or dynamic control flow.
- Keep compile boundaries stable: shapes, dtypes, and static arguments should not drift without reason.
- Do not claim speedups without a benchmark that separates compile time from steady-state execution and uses `block_until_ready()`.
- Escalate to caching, donation, rematerialization, sharding, host offloading, or Pallas only when the workload and measurements justify it.
- Use transfer guard when accidental host/device movement is suspected.

## First move

If the user gave existing code, audit it before rewriting hot paths:

```bash
python $SKILLS_DIR/jax-fast-code/scripts/jax_fast_code.py audit \
  --path /absolute/path/to/file.py
```

If the user is asking for speed, scaffold a benchmark harness before making claims:

```bash
python $SKILLS_DIR/jax-fast-code/scripts/jax_fast_code.py scaffold-benchmark \
  --output-dir ./benchmarks \
  --module my_module \
  --callable train_step
```

Use the machine-readable contract as the system of record:

```bash
python $SKILLS_DIR/jax-fast-code/scripts/jax_fast_code.py show-contracts
```

## Workflow

1. Classify the workload.
   - Elementwise or batched independent work -> broadcasting or `vmap`.
   - Sequential state -> `lax.scan` or loop primitives.
   - Multi-device throughput -> sharding-aware design.
   - Kernel-shaped hotspot after profiling -> consider Pallas.
2. Keep the implementation compiler-friendly.
   - Move I/O, logging, and Python-only setup out of transformed regions.
   - Keep arrays on device across the hot path.
   - Avoid data-dependent Python branching on traced values.
3. Audit or reason about the likely bottlenecks.
   - Python loops in hot code
   - repeated inner `grad` or `hessian`
   - recompilation triggers
   - host/device synchronization
4. Benchmark correctly.
   - Warm up compilation.
   - Measure steady-state runs with `block_until_ready()`.
   - Compare against the pre-change implementation when available.
5. Escalate only if measured results justify it.
   - persistent compilation cache
   - donation
   - remat or offloading
   - sharding
   - Pallas

## Operating rules

- Do not blindly replace every loop with `vmap`.
- Do not leave `open`, `pickle.load`, `scipy.io.loadmat`, `numpy.asarray`, `.item()`, `.tolist()`, or similar host-side operations in the hot path.
- Do not put correctness-preserving but performance-damaging Python logic inside a jitted step just because it "works."
- Prefer one large batched or fused model pass over many small calls when the work is independent.
- When optimizing scientific JAX, inspect autodiff structure directly. A naive `grad` or `hessian` pattern can dominate runtime.
- Be explicit about precision choices. Use reduced precision only when hardware and numerical tolerance justify it.
- Be explicit about hardware assumptions. CPU, single-GPU, and multi-device optimization are different targets.

## References

- Core contract: `references/performance_contract.md`
- Transformation choice: `references/transformation_ladder.md`
- Autodiff-heavy scientific patterns: `references/autodiff_patterns.md`
- Compilation, memory, and cache rules: `references/compilation_memory.md`
- Benchmarking and profiling protocol: `references/measurement_and_profiling.md`
- Distilled lessons from local reference code: `references/reference_patterns.md`

## Scripts

- `scripts/jax_fast_code.py show-contracts`
  - Emits the machine-readable fast-JAX contract.
- `scripts/jax_fast_code.py audit --path <file>`
  - Flags high-probability JAX performance hazards and reports preserved good patterns.
- `scripts/jax_fast_code.py scaffold-benchmark --output-dir <dir> --module <module> --callable <fn>`
  - Generates a reusable benchmark harness that separates compile time from steady-state timing.
