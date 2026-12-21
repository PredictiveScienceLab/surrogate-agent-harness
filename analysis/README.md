# analysis/

Scripts that turn `results/` into the paper's tables and figures. `paper/` holds the scripts the paper is built
with, changed only in where they read and write.

| script | reads | writes |
|---|---|---|
| `paper/cases_table.py` | `results/cases.json` | `results/paper/tables.tex` (`\tablecases`) |
| `paper/render_tables.py` | `results/runs.csv` | `results/paper/tables.tex` (pass counts, session time, cost, median error) |
| `paper/failure_bars.py` | `results/runs.csv` | `results/paper/figures/failure_bars.{pdf,png}` |
| `paper/accuracy.py` | `results/runs.csv` | `results/paper/figures/accuracy.{pdf,png}` |
| `paper/posterior_autoinjector.py` | `results/runs.csv` | `results/paper/figures/posterior_autoinjector.{pdf,png}` |
| `deadline_file_table.py` | `results/sessions/session_extras.csv`, `results/runs.csv` | `results/paper/deadline_file_by_arm.csv` |
| `run_all.py` | | runs all of the above and fails if a table changed |

`paper/_data.py` is the one place that reads `results/`; `paper/_tables.py` writes one macro per table into
`tables.tex`; `paper/_style.py` holds colors and labels.
