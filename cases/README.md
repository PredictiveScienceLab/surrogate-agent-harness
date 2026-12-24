# cases/

One folder per case, with the same file names in each.
All ten cases of the study have a folder.

| file | what it is |
|---|---|
| `PROMPT.md` | the brief the agent read, byte for byte |
| `expected.yaml` | the graded metric and the gate (`metrics:`, `threshold`) |
| `budget.yaml` | the time limit (`budget.session.max_seconds`) |
| `bundle.yaml`, `response.schema.json` | case metadata read by the harness |
| `workspace/` | what the agent's workspace started with: `simulator.py` (or the data files, for a dataset case) and `requirements.txt` |
| `workspace/golden_manifest.json` | the golden test set: generator, seed, parameters, shapes, SHA-256 |
| `workspace/gen_golden_testset.py` | regenerates the golden test set (kept out of the agent's capsule, like the manifest) |

`expected.yaml`, `budget.yaml` and `bundle.yaml` are stored without comments, which is how each capsule held them.
A few cases carry more: `concrete/source/` (the original table), `concrete/capsule_excludes.txt` and
`autoinjector/capsule_excludes.txt` (files kept out of the capsule), `mechanical-mnist/host/` (the solver, which runs on the cluster, and its golden test set generator),
`kelvin-helmholtz/workspace/gen_testdata_chunked.py`.

## Golden test sets

The arrays are not in the repository. Regenerate one with the case's generator, for example

```bash
cd cases/darcy/workspace && python gen_golden_testset.py .
```

and check it against the manifest (`harness/grade_model.py` does this before grading). What to expect:

- A regenerated set matches the manifest's SHA-256 only on the platform the manifest names. Elsewhere, sparse and
  FFT solvers differ in the last bits; the manifests say so case by case.
- **Kuramoto-Sivashinsky is chaotic.** A set regenerated on another device can differ at order one at late times.
  Its numbers in `results/` are comparable only with a model graded on the original arrays.
- Kelvin-Helmholtz (about 17 GB) and Mechanical MNIST are generated on a cluster.
- **Autoinjector is not generated from a seed.** Its golden test set is a held-out file of 500 runs,
  `workspace/data/test_data.xlsx`, which is in the repository; `gen_golden_testset.py` reads it and reproduces the
  manifest's SHA-256. `capsule_excludes.txt` keeps the file out of the agent's capsule. The agent's table is
  `workspace/data/training_data.xlsx` (10,000 runs).

The original arrays are kept by the authors and can be deposited on request.

## Third-party material

The license texts for the MIT- and BSD-licensed material are in `THIRD_PARTY_NOTICES.md` at the top of the
repository, which also covers the Clawpack wheel in `harness/p7_env/wheels/`.

- `burgers/workspace/simulator.py`, `kelvin-helmholtz/workspace/simulator.py` and
  `kelvin-helmholtz/workspace/gen_testdata_chunked.py` are adapted from PDEBench (Takamoto et al., NeurIPS 2022) and
  carry its license header, which limits redistribution to non-commercial research. **Unresolved before release.**
- `mechanical-mnist/host/mm_solver.py` is adapted from the Mechanical MNIST authors' code (Lejeune, 2020), which is
  under the MIT license.
- `diffusion-reaction/workspace/simulator.py` and `shallow-water/workspace/simulator.py` are adapted from the
  MIT-licensed part of PDEBench.
- `concrete/` uses the UCI Concrete Compressive Strength dataset (Yeh, 1998).
- `autoinjector/workspace/data/` (`training_data.xlsx`, `test_data.xlsx`) is simulation data from the spring-driven
  autoinjector model of Zhong, Bilionis and Ardekani (Int. J. Pharm. 617, 2022).
- `beams2d` imports EngiBench at run time; none of its source is in this repository.
