#!/usr/bin/env python3
"""Render the case table (\\tablecases in results/paper/tables.tex): one row per benchmark problem.

Gate, time limit, graded metric and golden test set size are read from results/cases.json. The
descriptive cell (inputs -> outputs) is transcribed from each case's brief. Standard library only.

Usage: python3 analysis/paper/cases_table.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _tables import write_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# case -> (label, inputs -> outputs)
ROWS = {
    "concrete": ("Concrete strength", r"$8 \to 1$"),
    "autoinjector": ("Autoinjector", r"$10 \to 4$"),
    "diffusion-reaction": ("Diffusion--reaction 2-D", r"$10 \times 50^2 \times 2 \to 91 \times 50^2 \times 2$"),
    "burgers": ("Burgers 1-D", r"$10 \times 1024 \to 190 \times 1024$"),
    "kelvin-helmholtz": ("Kelvin--Helmholtz 2-D", r"$10 \times 1024^2 \times 4 \to 11 \times 1024^2 \times 4$"),
    "darcy": ("Darcy flow 2-D", r"$128^2 \to 128^2$"),
    "shallow-water": ("Shallow water 2-D", r"$10 \times 128^2 \to 91 \times 128^2$"),
    "kuramoto-sivashinsky": ("Kuramoto--Sivashinsky 1-D", r"$10 \times 256 \to 100 \times 256$"),
    "beams2d": ("Beams2D compliance", r"$5\,001 \to 1$"),
    "mechanical-mnist": ("Mechanical MNIST", r"$784 \to 1$"),
}

_PRESENT = {c["case"] for c in json.loads((ROOT / "results" / "cases.json").read_text())["cases"]}
GROUPS = [  # (heading, cases), grouped by the map the surrogate learns, in order of output size
    (heading, [k for k in keys if k in _PRESENT]) for heading, keys in [
        ("Tabular datasets", ["concrete", "autoinjector"]),
        ("Field-to-scalar simulators", ["beams2d", "mechanical-mnist"]),
        ("Field-to-field simulators", ["darcy", "burgers", "kuramoto-sivashinsky", "diffusion-reaction",
                                       "shallow-water", "kelvin-helmholtz"]),
    ]
]

# Footnote mark by graded metric. a: mean of the four per-output nRMSEs. b: PDEBench's
# per-frame nRMSE. c: mean absolute percentage error, gate in percent.
MARK = {"nrmse": "", "nrmse_per_output": r"$^{a}$", "pdebench_nrmse": r"$^{b}$", "mape": r"$^{c}$"}


def n_test(c):
    return rf"{c['golden_test_set_size']:,}".replace(",", r"\,")


def gate(c):
    g = f"{c['gate']:g}"
    if c["metric"] == "mape":
        assert "percent" in c["gate_unit"], c["gate_unit"]
        g += r"\%"
    return g + MARK[c["metric"]]


def cap(c):
    """Session time limit in minutes."""
    return c["time_limit_minutes"]


def main():
    d = json.loads((ROOT / "results" / "cases.json").read_text())
    cases = {c["case"]: c for c in d["cases"]}
    assert set(cases) == {k for _, ks in GROUPS for k in ks}, sorted(cases)
    lines = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l p{1.75in} r r r@{}}", r"\toprule",
             r"case & inputs $\to$ outputs & golden & gate & cap \\", r"\midrule"]
    for heading, keys in GROUPS:
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{heading}}}}} \\")
        for k in keys:
            c = cases[k]
            label, io = ROWS[k]
            lines.append(f"{label} & {io} & {n_test(c)} & {gate(c)} & {cap(c)} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write_table("cases", lines, "analysis/paper/cases_table.py")


if __name__ == "__main__":
    main()
