# AGENTS.md

Map of this repository for a coding agent. People: read `README.md`.

## What this is

A finished study: 300 agent sessions on 10 surrogate-modeling cases, three arms (`bare`, `guided`,
`planning`), ten sessions per case and arm. The results are data, not work in progress.

## Do not touch

- **Golden test sets.** `cases/<case>/workspace/golden_manifest.json` and the arrays it describes (`X_test.npy`,
  `Y_test.npy`, generated locally, never committed). Never edit a manifest, never regenerate arrays over existing
  ones, never copy the arrays anywhere an agent session can read. A session that has seen them is void. The same
  holds for `cases/autoinjector/workspace/data/test_data.xlsx`, the committed file those arrays are built from.
- **`results/`.** `runs.csv` and `results/sessions/*.csv` are the record of the study. Do not edit, re-sort or
  re-derive them. `results/paper/` is generated: change the script, not the output.
- **`cases/<case>/PROMPT.md`, `expected.yaml`, `budget.yaml`.** The brief, the gate and the time limit the
  sessions ran under. Changing one makes new sessions incomparable with `results/`.
- **`skills/` and `harness/agent_rules.md`.** What the agents were given, as given.

## Files and what they mean

| path | meaning |
|---|---|
| `results/runs.csv` | one row per session; columns in `results/SCHEMA.md` |
| `results/cases.json` | per case: metric, gate, time limit, golden test set size; arms; pinned model and client |
| `results/sessions/*.csv` | per-session side tables, keyed by `session` |
| `results/paper/tables.tex` | generated LaTeX table bodies, one macro per table |
| `cases/<case>/PROMPT.md` | the brief the agent read |
| `cases/<case>/expected.yaml` | graded metric and gate (`metrics:` block, `threshold`) |
| `cases/<case>/budget.yaml` | time limit (`budget.session.max_seconds`) |
| `cases/<case>/workspace/` | what the agent's workspace started with: simulator or data, requirements |
| `cases/<case>/workspace/golden_manifest.json` | generator, seed, parameters, shapes and SHA-256 of the golden test set |
| `skills/arms.json` | skills installed per arm |
| `harness/study_run.py` | launcher: builds one capsule per session, runs it, grades it |
| `harness/run_session.py` | the launcher with the paper's arm names and the reported configuration |
| `harness/harness.py` | runs inside the capsule: assembles the prompt, starts the agent, enforces the time limit |
| `harness/capsule/isolated_agent_runs.py` | the capsule tool |
| `harness/golden_grade.py`, `harness/grade_model.py` | grading outside the capsule; the second grades one model directory |
| `harness/deliverable_contract.py` | what a session must deliver |
| `evaluation/evaluate.py` | the evaluator: error, gate, differentiability and passthrough checks |
| `harness/p7_pins.json`, `harness/p7_env/` | pinned model, effort, client version; pinned packages per case |

Arm names: paper `guided` = code `skills`; paper `planning` = code `full`. `--phase7` = the configuration reported.

## Commands that work

```bash
python analysis/run_all.py                                   # regenerate results/paper, check tables unchanged
python -m pytest -q harness/tests evaluation/tests           # unit tests; four known failures, see harness/README.md
python harness/grade_model.py --case <case> --model-dir DIR  # grade one model; needs that case's golden arrays
python harness/run_session.py --case <case> --arm <arm> --experiment <id> --dry-run
```

Install into a local virtual environment only (`uv venv`, `uv pip install -r environment/requirements-*.txt`).
Starting a real session spends money and, for the cluster cases, cluster time: do not start one unless asked.
