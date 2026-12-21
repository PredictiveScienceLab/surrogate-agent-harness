# Measurement and Profiling

Benchmark protocol:
1. Warm up compilation first.
2. Measure steady-state runs separately.
3. Synchronize with `block_until_ready()`.
4. Report compile-plus-first-run time and steady-state time separately.
5. Record device information with the result.

Profiling protocol:
- Use the benchmark harness before making structural claims.
- Use JAX profiling when timings say a hotspot remains.
- Escalate to sharding or Pallas only after the profile points there.

Benchmarking mistakes to avoid:
- Timing only dispatch without synchronization.
- Comparing first-run compile time against warmed-up steady-state time.
- Claiming a speedup without controlling shapes or dtypes.
