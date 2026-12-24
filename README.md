# surrogate-agent-harness

Code, cases and results of the study *A harness for evaluating coding agents that build surrogate models*
(M. Bolt, M. Reimer, I. Bilionis, School of Mechanical Engineering, Purdue University).

A coding agent is given a scientific simulator or a dataset, a time limit and an accuracy threshold, and has to
deliver a surrogate model. A harness runs each session in an isolated capsule and grades the delivered model on a
golden test set the agent never sees. The study compares three arms that differ only in the skills installed for
the agent:

| arm | skills installed |
|---|---|
| bare | 1: access to the compute cluster |
| guided | 9: the method skills, a short prose guide to choosing among them, and the cluster skill |
| planning | 10: the method skills, an orchestrator that plans the work as a graph of steps, and the cluster skill |

Each arm ran 10 sessions on each case. This repository holds 300 sessions on 10 cases.

> **Status: pre-release.** The code is under the MIT license (see `LICENSE`). Third-party material keeps its own terms (see `cases/README.md`).
> The case folder of one case, Autoinjector (brief, data, simulator, golden test set manifest), is withheld until its release is cleared. Its 30 sessions are in `results/` like every other case's.

## Layout

| folder | what it holds | paper |
|---|---|---|
| `harness/` | the launcher, the capsule tool, the session harness, the grader's host side and the deliverable contract | Sections 2.1 to 2.3, Appendix A |
| `evaluation/` | the evaluator that computes the graded error and applies the gate | Section 2.3 |
| `skills/` | the ten skills, and `arms.json`, which says which arm installs which | Sections 2.4 and 3.1 |
| `cases/` | one folder per case: brief, gate, time limit, simulator or data, golden test set manifest | Section 3.3, Appendix B |
| `results/` | `runs.csv`, one row per session, with per-session side tables | Section 4, Appendix C |
| `analysis/` | the scripts that turn `results/` into the paper's tables and figures | Section 4 |
| `environment/` | pinned Python environments, model and client versions | Sections 2.2 and 3.1 |

`AGENTS.md` is the same map written for a coding agent.

## From the paper to the files

| in the paper | file | made by |
|---|---|---|
| Table of cases (`tab:cases`) | `results/paper/tables.tex`, macro `\tablecases` | `analysis/paper/cases_table.py` from `results/cases.json` |
| Pass counts by case and arm (`tab:pass-counts`) | `results/paper/tables.tex`, `\tablepasscounts` | `analysis/paper/render_tables.py` from `results/runs.csv` |
| Session time (`tab:wall-time`) | `results/paper/tables.tex`, `\tablewalltime` | `analysis/paper/render_tables.py` |
| Cost (`tab:cost`) | `results/paper/tables.tex`, `\tablecost` | `analysis/paper/render_tables.py` |
| Deadline file against time limit (`tab:deadline-file`) | `results/paper/deadline_file_by_arm.csv` | `analysis/deadline_file_table.py` from `results/sessions/session_extras.csv` |
| Outcomes by arm (`fig:failure-bars`) | `results/paper/figures/failure_bars.pdf` | `analysis/paper/failure_bars.py` |
| Error against the gate (`fig:accuracy`) | `results/paper/figures/accuracy.pdf` | `analysis/paper/accuracy.py` |
| Posterior of the pass rate (`fig:posterior-autoinjector`) | `results/paper/figures/posterior_autoinjector.pdf` | `analysis/paper/posterior_autoinjector.py` |
| Appendix C counts (doctor use, copied default files, installs, grader retry, refused launches) | `results/tables/*.csv` | computed in the lab from the session transcripts; per-session inputs are in `results/sessions/` |

Not reproducible from this repository alone: the table of training-set sizes (`tab:samples`), which is read from
each session's files, and the per-case example figures of Appendix B, which are drawn from the golden test set arrays.
The transcripts of all sessions are archived by the authors and available on request.

## Regenerate the paper's tables

```bash
uv venv && source .venv/bin/activate
uv pip install -r environment/requirements-analysis.txt
python analysis/run_all.py          # rewrites results/paper/ and checks the tables did not change
```

`run_all.py` fails if a regenerated table differs from the committed one. Figures are redrawn; their files carry a
creation time, so they are not compared.

## Grade one model

The golden test set arrays are not in the repository. Each case's `workspace/golden_manifest.json` names the
generator, its seed and parameters, and the SHA-256 of the arrays (see `cases/README.md`). For Darcy flow, which
takes seconds:

```bash
uv pip install -r environment/requirements-grading.txt
(cd cases/darcy/workspace && python gen_golden_testset.py .)     # writes X_test.npy and Y_test.npy
python harness/grade_model.py --case darcy --model-dir /path/to/deliverable
```

`/path/to/deliverable` holds a `model.py` with `load_model()` and `predict()` and the weights it loads
(`harness/deliverable_contract.py` states the full contract). The script prints the graded error, the gate and
`passed`, using the same evaluator and gate as every session of the study.

## Run one session

A session needs Claude Code at the pinned version, a login for it, and the case's golden test set on the machine.
The cluster cases also need a SLURM cluster reached over SSH and a `cluster-slurm` configuration.

```bash
python harness/run_session.py --case darcy --arm guided --experiment my-darcy-guided-01 --dry-run
```

`--dry-run` prints the capsule command without starting anything; drop it to run. The launcher stops, dry run included, when the installed Claude Code is not the pinned version (`environment/versions.json`). The session's capsule lands
under `.iar/experiments/<experiment>/`, and the launcher grades the delivered model when the session ends.
`harness/README.md` describes the pieces and what is specific to the cluster the study used.

## Names

The paper's names are used throughout: arms `bare`, `guided`, `planning`; cases as in `cases/`. The harness code
is the code as it ran, and inside it the guided arm is `skills`, the planning arm is `full`, and the reported
configuration is switched on by `--phase7` (`harness/run_session.py` does both translations). Each session has a
public id, `<case>-<arm>-<NN>`; `results/SCHEMA.md` documents the column that keeps the id used in the lab.

## Citing

See `CITATION.cff`.
