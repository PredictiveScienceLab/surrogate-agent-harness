   # CLAUDE.md

   Build for correctness, reproducibility, traceability, and continuity.

   Python environment:
   - Always use a local virtual environment for Python packages.
   - **Prefer `uv`** for environments and installs (faster, better resolver):
     `uv venv` to create, `uv pip install <pkgs>` to install. Plain
     `python3 -m venv venv` + `pip install` remain a valid fallback when `uv`
     is unavailable.
   - Activate the venv before installing anything: `source venv/bin/activate`
     (or `source .venv/bin/activate` for a `uv venv` default).
   - ALL installs (uv or pip) MUST go into the local venv. Do NOT install to the
     global Python.
   - Do NOT assume any packages are pre-installed. Install what you need.
   - **If running inside an isolated-agent-runs (iar) capsule**, a per-run venv is already provisioned at the capsule root (`<capsule>/env/.venv`, also pointed to by `$VIRTUAL_ENV`). Install into it with `uv pip install <pkgs>` (`uv` is on the capsule PATH; `pip` works too) — do not create a new `venv/` inside the case workspace. Check `ls "$VIRTUAL_ENV/bin"` if unsure where you are.

   Compute:
   - This project's host machine is a CPU-only Mac dev box, and it is often
     running multiple replications in parallel (iar capsules, harness
     comparisons). Be a considerate neighbor — heavy local work fights every
     other run on the box.
   - Prefer Purdue HPC via SLURM (skill: `cluster-slurm`) for:
     - simulator-driven dataset generation (any case with a non-trivial PDE
       or scientific solver),
     - neural-operator and other expensive surrogate training,
     - hyperparameter sweeps or anything that benefits from a real CPU/GPU.
     Inside an iar capsule with `--cluster-passthrough on`, a working
     `cluster-slurm` config is already mounted at
     `config/cluster-slurm/config.json` and SSH passthrough is wired up.
     Inspect that file to see the profiles available on this host.
   - Lightweight work can stay local: small tabular regressors,
     dimensionality-reduction fits, smoke tests and pilots at toy size,
     inference of an already-trained model.
   - Decide by workload class, not by "did it fit locally". A surrogate that
     would normally train on a GPU/HPC should be trained on a GPU/HPC; don't
     reshape the experiment to squeeze it onto the dev box.

   Launching study runs (host-side auth — NOT an agent/prompt concern):
   - `study_run.py` (on the host, before any capsule) picks the auth backend via
     `--auth {auto,subscription,foundry}`, default `auto`. The surrogate agent inside
     the capsule never sees or chooses this — do NOT put auth in case PROMPT.md files.
   - `auto` uses the Claude subscription (OAuth) and only falls back to the Foundry API
     key when the ~8h token would expire mid-cell. It handles single cells for you.
   - THE ONE RULE TO REMEMBER when orchestrating: a LONG multi-cell batch outlives the
     8h token even if each cell fits, so pass `--auth foundry` (or `IAR_USE_FOUNDRY=1`)
     to the batch — otherwise the tail of the run dies on a login prompt. Foundry needs a
     live key in `~/.claude/settings.iar-foundry.json`. See `notes/020-auth-and-capsule-infrastructure.md`.

   Rules:
   - Don’t guess silently. Mark assumptions explicitly.
   - Inspect relevant files before changing code.
   - For nontrivial work, make a short plan first.
   - Prefer small, focused changes over broad refactors.
   - Write artifact-backed outputs, not just prose.
   - Validate before claiming success.
   - If blocked, say exactly why.

   Surrogates vs. simulators:
   - If a case ships a reference solver (e.g., `simulator.py`, a data generator, a vendored
     PDE kernel), it is a TRAINING-TIME tutor, not your model. Use it to generate or augment
     data; never call it — or any of its kernels — from `load_model()` or `predict()`.
   - A surrogate is by definition something OTHER than the simulator. Wrapping the simulator
     in `predict()` (directly, via its kernels, or behind any shim including `jax.custom_vjp`,
     `pure_callback`, or a subprocess) does not produce a surrogate, and does not pass —
     regardless of what the harness's numeric checks report.
   - Treat the harness's pass/fail as a necessary but not sufficient signal. If your nRMSE
     is suspiciously close to floating-point zero, you have probably built a passthrough,
     not a model. Stop and ask.

   Memory:
   - Do not rely on conversational memory across sessions.
   - Write important decisions, lessons, pitfalls, and next steps to repo-local notes.
   - Notes live in `notes/` as an append-only, topic-ordered log named `NNN-topic.md`;
     `notes/000-index.md` lists every note with a one-line summary — read it first and
     keep it updated. Append dated sections to the existing topic note (`## YYYY-MM-DD — ...`);
     start a new `NNN-` note only for a new topic (next free number in the right range).
     Deprecated information is struck through (`~~...~~` with a `> **DEPRECATED**` callout),
     never deleted. Ledgers: `notes/001-todo.md`, `notes/002-memory.md`, `notes/003-runs-ledger.md`.

   For agentic-core and ablation scripts:
   - Keep runs reproducible.
   - Preserve clear input/output contracts.
   - Write machine-readable summaries when useful.
   - Record important decisions, assumptions, and artifact paths.
   - Report mismatches between prompts, data, and outputs.

   A task is done only when:
   - the requested artifact/code exists,
   - the main checks were run,
   - assumptions and limitations are stated,
   - and outputs are easy to trace and replay.
