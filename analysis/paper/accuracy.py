#!/usr/bin/env python
"""Golden test set error by case and arm, as a fraction of the case's threshold.

The ten cases are no longer graded on one metric (nRMSE, per-output nRMSE, PDEBench's nRMSE,
MAPE), so each session's error is divided by its case's gate and the gate is the line at 1.
One marker per (case, arm) at the median over the counted sessions that delivered a gradable
model; the bar spans the best to the worst session. Sessions with no gradable model have no
error and are left out (failure_bars carries the counts); an open marker means a
single graded session. Marker shape also encodes the arm.

Reads results/runs.csv (_data.py).
Writes results/paper/figures/accuracy.{pdf,png}.
"""
from __future__ import annotations
import collections
import csv
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _style import *  # noqa
from _data import CASE_ORDER, LABEL, run_rows
import numpy as np

SISTER = Path(os.environ.get("SURROGATE_SKILL_DIR", Path.home() / "dev/surrogate-skill"))
HERE = Path(__file__).resolve().parents[2]
CASES = [(c, LABEL[c].replace("--", "\u2013")) for c in CASE_ORDER]  # paper order, labels as in tables/
FLOOR = 1e-4  # below every graded session; asserted in main
PANEL = "#f1f1ee"
OFF = {"bare": -0.26, "guided": 0.0, "planning": 0.26}
MK = {"bare": "o", "guided": "s", "planning": "^"}
MS = {"bare": 6.5, "guided": 6.0, "planning": 7.2}
FS_TICK, FS_LABEL, FS_LEGEND = 11.5, 12.5, 10.5


def main(layout="side", caps=True, out=None):
    """layout: "side" offsets the three arms within a case column; "overlay" stacks them at the
    case center with the shortest range drawn last (on top). caps: cap-tipped range bars."""
    rows = []
    rows += run_rows()
    vals, gate = collections.defaultdict(list), {}
    for r in rows:
        g = float(r["threshold"])
        assert gate.setdefault(r["case"], g) == g, r["case"]
        if r["discrepancy"]:
            vals[(r["case"], r["arm"])].append(float(r["discrepancy"]) / g)
    assert min(min(v) for v in vals.values()) > FLOOR
    top = max(max(v) for v in vals.values())

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for ci, (case, _) in enumerate(CASES):
        if ci % 2 == 1:
            ax.axvspan(ci - 0.5, ci + 0.5, color=PANEL, zorder=0, lw=0)
        arms = [a for a in ARMS if len(vals[(case, a)])]
        # draw order: longest log-range first so the shortest ends up on top (matters when overlaid)
        rng = {a: np.ptp(np.log10(np.clip(vals[(case, a)], FLOOR, None))) for a in arms}
        order = sorted(arms, key=lambda a: -rng[a])
        for k, arm in enumerate(order):
            v = np.clip(np.array(vals[(case, arm)]), FLOOR, None)
            c = ARM_COLOR[arm]
            if layout == "overlay":
                x, lw, cw = ci, 3.0 - 0.6 * k, 0.20 - 0.05 * k   # nested: widest line and cap underneath
            else:
                x, lw, cw = ci + OFF[arm], 1.8, 0.09
            if len(v) > 1:
                ax.plot([x, x], [v.min(), v.max()], color=c, lw=lw, zorder=3 + 0.1 * k,
                        solid_capstyle="butt" if caps else "round")
                if caps:
                    for y in (v.min(), v.max()):
                        ax.plot([x - cw, x + cw], [y, y], color=c, lw=lw * 0.6, zorder=3 + 0.1 * k,
                                solid_capstyle="butt")
            single = len(v) == 1
            ax.plot([x], [np.median(v)], marker=MK[arm], ms=MS[arm], mfc="white" if single else c,
                    mec=c, mew=1.5, ls="", zorder=5 + 0.1 * k)

    ax.set_yscale("log")
    ax.axhline(1.0, color=INK, lw=1.5, zorder=4)
    ax.set_ylim(FLOOR, max(10.0, top * 1.5))
    ax.set_xlim(-0.5, len(CASES) - 0.5)
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([l for _, l in CASES], fontsize=FS_TICK, color=INK, rotation=35, ha="right",
                       rotation_mode="anchor")
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_yticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "$1$", "$10$"], fontsize=FS_TICK)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(axis="y", colors=INK, length=3, width=0.6)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("golden test set error / gate", fontsize=FS_LABEL, color=INK)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.grid(axis="y", color="#dcdcd8", lw=0.5, zorder=1)
    ax.set_axisbelow(True)

    handles = [plt.Line2D([], [], marker=MK[a], ms=MS[a], mfc=ARM_COLOR[a], mec=ARM_COLOR[a], ls="-", lw=1.8,
                          color=ARM_COLOR[a], label=ARM_LABEL[a]) for a in ARMS]
    handles += [plt.Line2D([], [], ls="-", lw=1.5, color=INK, label="gate")]
    if any(len(v) == 1 for v in vals.values()):  # the open marker is explained only when one is drawn
        handles += [plt.Line2D([], [], marker="o", ms=6.5, mfc="white", mec=INK2, mew=1.5, ls="", label="one graded session")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=FS_LEGEND, frameon=False,
              handlelength=1.2, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.2, labelcolor=INK)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.98, bottom=0.36)

    out = Path(out) if out else HERE / "results/paper/figures/accuracy"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layout", choices=["side", "overlay"], default="side")
    ap.add_argument("--no-caps", dest="caps", action="store_false", help="round-ended range bars instead of caps")
    ap.add_argument("--out", help="output stem (default results/paper/figures/accuracy)")
    a = ap.parse_args()
    main(a.layout, a.caps, a.out)
