#!/usr/bin/env python
"""Stacked outcome bars: one bar per arm over the counted sessions; passes at the bottom, failures on top.

Reads results/runs.csv (_data.py). Failure kinds (_data.outcome):
no usable model at the end of the session; model graded over the error threshold; model within the
threshold that failed another check. The axis runs to the planned sessions per arm, so a bar stops
short of the top while sessions are still outstanding.
Writes results/paper/figures/failure_bars.{pdf,png}.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _data import CASE_ORDER, PLANNED, outcome, run_rows  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SISTER = Path(os.environ.get("SURROGATE_SKILL_DIR", Path.home() / "dev/surrogate-skill"))
HERE = Path(__file__).resolve().parents[2]
ARMS = ("bare", "guided", "planning")
ARM_LABEL = {"bare": "Bare", "guided": "Guided", "planning": "Planning"}
try:  # seaborn's default palette; same hex values as a fallback when seaborn is absent
    import seaborn as sns
    PALETTE = sns.color_palette().as_hex()
except ImportError:
    PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
ARM_COLOR = dict(zip(("bare", "guided", "planning"), PALETTE))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/paper/figures/failure_bars")
    args = ap.parse_args()
    tot = {arm: Counter() for arm in ARMS}
    for r in run_rows():
        tot[r["arm"]][outcome(r)] += 1
    kinds = [k for k in ("nd", "gate", "check") if any(tot[a][k] for a in ARMS)]
    style = {"nd": dict(color="white", hatch="////"), "gate": dict(color="0.75"), "check": dict(color="0.35")}
    name = {"nd": "no usable model", "gate": "over the error threshold", "check": "failed another check"}
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    fig.subplots_adjust(left=0.16, right=0.62, top=0.97, bottom=0.14)
    w = 0.62
    n = PLANNED * len(CASE_ORDER)
    for j, arm in enumerate(ARMS):
        c = tot[arm]
        p = c["pass"]
        ax.bar(j, p, w, color=ARM_COLOR[arm], edgecolor="none")
        ax.text(j, p / 2, str(p), ha="center", va="center", color="white", fontsize=8)
        base = p
        labels = []
        for k in kinds:
            if c[k]:
                ax.bar(j, c[k], w, bottom=base, edgecolor=ARM_COLOR[arm], lw=0.8, **style[k])
                labels.append(str(c[k]))
                base += c[k]
        if labels:  # the failure segments are thin: their counts go above the bar, bottom segment first
            ax.text(j, base + 1.5, " + ".join(labels), ha="center", va="bottom", fontsize=7, color="0.2")
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS])
    ax.set_xlim(-0.6, len(ARMS) - 0.4); ax.set_ylim(0, n * 1.08)
    ax.set_yticks([0, n // 4, n // 2, 3 * n // 4, n])
    ax.set_ylabel(f"sessions (of {n} per arm)", labelpad=2)
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor="0.45", edgecolor="none", label="passed")]
    handles += [Patch(facecolor=style[k]["color"], edgecolor="0.45", hatch=style[k].get("hatch"), label=name[k]) for k in kinds]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=7,
              handlelength=1.6, handleheight=1.3, labelspacing=0.9, borderaxespad=0)
    out = HERE / args.out
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02); fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out.with_suffix(".pdf"), {a: dict(tot[a]) for a in ARMS})


if __name__ == "__main__":
    main()
