# Compilation, Cache, and Memory

Compilation stability:
- Keep hot function signatures shape-stable.
- Separate static configuration from dynamic tensor inputs.
- Avoid feeding ever-changing Python objects into `jit`.
- Be skeptical of dynamic-shape allocation inside hot paths unless shape polymorphism is intentional and supported.

Persistent compilation cache:
- Use it for repeated runs with the same shapes and transforms.
- Enable it early when compile time matters across jobs or sessions.

Donation:
- Consider `donate_argnums` or `donate_argnames` on large-state update steps.
- Donation is most useful on training or simulation steps that overwrite old state.

Memory pressure:
- Use `jax.remat` when recomputation is a better tradeoff than activation storage.
- Consider host offloading only when memory is the real bottleneck and transfer cost is acceptable.

Transfers and synchronization:
- Keep arrays on device throughout the hot path.
- Use transfer guard when debugging accidental host/device movement.
- Treat `numpy.asarray`, `device_get`, or scalar conversions as likely sync points.
- Host callbacks and explicit host transfers are tools of last resort in performance-sensitive regions.
