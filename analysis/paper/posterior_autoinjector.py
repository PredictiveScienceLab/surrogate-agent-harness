#!/usr/bin/env python
"""Prior and posterior of the pass rate for the Autoinjector case, one curve per arm.

The model is the one of the statistics section: a uniform prior on the pass rate and one pass or
fail per session, so the posterior after S passes in R sessions is Beta(S + 1, R - S + 1). The
dashed vertical line is the pass rate the reliability claim names (THETA0). The pass counts are
read from the counted sessions in place (_data.py), and the script refuses to draw a cell that
does not have all its planned sessions.

Writes results/paper/figures/posterior_autoinjector.{pdf,png}.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _style import *  # noqa: F401,F403
from _data import PLANNED, cells, complete  # noqa: E402
import numpy as np

HERE = Path(__file__).resolve().parents[2]
CASE = "autoinjector"
THETA0 = 0.75


def beta_pdf(x, a, b):
    logc = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    lx = (a - 1) * np.log(x) if a != 1 else 0.0      # a zero exponent must not meet log(0)
    l1 = (b - 1) * np.log1p(-x) if b != 1 else 0.0
    return np.exp(logc + lx + l1)


def main():
    cs = cells()
    x = np.linspace(0.0, 1.0, 1001)
    np.seterr(divide="ignore")
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot([0, 1], [1, 1], color=INK2, lw=1.0, ls=(0, (4, 2)), label="prior")
    for arm in ARMS:
        rs = cs[(CASE, arm)]
        assert complete(rs), (arm, len(rs))
        s = sum(r["passed"] == "True" for r in rs)
        y = beta_pdf(x, s + 1, PLANNED - s + 1)
        ax.plot(x, y, color=ARM_COLOR[arm], lw=1.6, label=f"{ARM_LABEL[arm]}, {s} of {PLANNED}")
        ax.fill_between(x, 0, y, where=x >= THETA0, color=ARM_COLOR[arm], alpha=0.18, lw=0)
    ax.axvline(THETA0, color=INK, lw=0.8, ls=":")
    ax.text(THETA0 - 0.015, 0.97, f"{THETA0:g}", transform=ax.get_xaxis_transform(), ha="right", va="top",
            fontsize=7, color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, None)
    ax.set_xlabel("pass rate"); ax.set_ylabel("probability density")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.17)
    out = HERE / "results/paper/figures/posterior_autoinjector"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
