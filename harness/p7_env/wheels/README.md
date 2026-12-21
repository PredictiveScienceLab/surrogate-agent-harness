# Prebuilt wheels for phase 7 capsules

PyPI ships `clawpack` 5.14.0 as source only for macOS arm64 / CPython 3.12. A source build inside a capsule
fails: the sandbox hides the `/opt` directory entry, so Homebrew's `gfortran` cannot locate its own `cc1` and
`f951`. The wheel here was built once on the Studio, outside a capsule, and is installed into every shallow-water
capsule by `harness/p7_env.py` (`PREBUILT`, `--find-links ... --only-binary clawpack`).

| file | SHA-256 | built |
|---|---|---|
| `clawpack-5.14.0-cp312-cp312-macosx_26_0_arm64.whl` | `4b8d7f9eabf5377f03b2025f75b44936747b8bd5787e23f8e820cec1b2ccc63c` | 2026-11-23, Studio, Homebrew GCC 16.2.0 |

Rebuild (on the Studio, not in a capsule):

```bash
uvx --python 3.12 pip wheel clawpack==5.14.0 --no-deps --no-binary clawpack -w harness/p7_env/wheels
```

A rebuilt wheel is a different binary: update the hash above and treat it as an environment change for the case.
The cluster environment has its own build of the same version (`harness/p7_env/cluster/`).
