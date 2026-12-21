# harness/

The code that ran the sessions, as it ran. Read top down:

| file | role |
|---|---|
| `run_session.py` | entry point with the paper's arm names; calls `study_run.py --phase7` |
| `study_run.py` | launcher. Checks the golden test set and the pinned versions, decides what the capsule may contain (one case, the arm's skills, no golden test set, no results), runs the capsule tool, then grades |
| `capsule/isolated_agent_runs.py` | capsule tool. Copies the project into a fresh directory with its own home, temp and package directories, installs the skills, runs the agent command under a sandbox |
| `harness.py` | runs inside the capsule. Assembles the prompt (brief, deliverable contract, `agent_rules.md`), starts Claude Code, enforces the time limit, runs the agent-side self-check |
| `deliverable_contract.py` | the text that tells the agent what to deliver, the same for every arm |
| `arm_prompts.py` | which skills each arm gets |
| `golden_grade.py` | grades a finished capsule against the golden test set, outside the capsule |
| `grade_model.py` | grades one model directory the same way, with no capsule |
| `p7_pins.py`, `p7_pins.json` | one model, one effort, one client version; checked before and inside every session |
| `p7_env.py`, `p7_env/` | the pinned package list installed into every capsule of a case |
| `p7_cluster.py`, `p7_gpu.py` | cluster configuration given to a capsule; one-GPU-job-at-a-time gate |
| `p7_external_data.py` | scans a transcript for downloads of outside data |
| `p7_ledger.py` | counts sessions per case and arm and refuses a launch beyond the plan |
| `strip_case_comments.py` | removes comments from the capsule's copy of a case's gate and budget files |
| `agent_rules.md` | the working rules given to every agent in every arm |

The evaluator is in `../evaluation/`.

## Names inside the code

The code keeps the names it ran under. `skills` is the guided arm and `full` is the planning arm. `--phase5`,
`--phase6` and `--phase7` are successive configurations of the harness; `--phase7` implies the other two and is the
one every reported session used. Files and identifiers starting with `p7` belong to that configuration.
`iar` is the capsule tool. Session ids of the form `p7r-<key>-<arm>-NN` are the ids `p7_ledger.py` counts.

## What was changed for this repository

The lab keeps this code in `tools/`; here it is in `harness/`, and paths and imports were rewritten to match.
Case folder names were changed to the names used here. The capsule tool, which the lab keeps outside its
repository, was copied in and the launcher pointed at it. The launcher keeps `results/`, `environment/` and the
top-level documents out of every capsule. The agent rules are read from `agent_rules.md`. User names, account
names and personal paths were replaced by placeholders.

## What is specific to the study's setup

- **Cluster.** The cluster cases were run on Purdue's Gautschi cluster. `p7_cluster.py` and `p7_gpu.py` name its
  queue profiles, and eight of the briefs name the cluster. Running those cases elsewhere means changing both.
- **Login.** `study_run.py` supports a Claude subscription login and an API key held in a settings file; it names
  the files it copies into a capsule. No credential is in this repository.
- **Platform.** The sandbox and the prebuilt wheel in `p7_env/wheels/` are for macOS on Apple silicon.

## Tests

```bash
python -m pytest -q harness/tests evaluation/tests
```

Four tests of `harness/tests/test_golden_grade.py` fail in this repository. Three need golden test set arrays on disk and fail the same way in the lab's checkout when the arrays are absent; the fourth builds a command for a case that is not part of the study.
