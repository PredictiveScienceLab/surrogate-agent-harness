#!/usr/bin/env python3
"""Fill the result tables from results/runs.csv (_data.py).

A number is printed only for a (case, arm) cell that has all its planned sessions.

Blocks of results/paper/tables.tex written (one macro each, see _tables.py):
  pass_counts   passes out of the planned sessions, by case and arm
  wall_time     session time limit, median session time in minutes and sessions stopped at the limit
  cost          API cost in USD: median per session, and the cell's total cost over its passes
  nrmse_median  median golden test set error over passing sessions (not placed in the paper)

Usage: python3 analysis/paper/render_tables.py
"""
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _data import ARMS, EXTRACT, KEYS, CASE_ID, META, PLANNED, cells, complete, run_rows  # noqa: E402
from _tables import write_table  # noqa: E402
from cases_table import GROUPS, ROWS, cap, gate  # noqa: E402

D = "--"
ME = "analysis/paper/render_tables.py"


def body(row):
    """One line per case in Table 1 order, a little space between the groups."""
    out = []
    for _, keys in GROUPS:
        out += [row(k) for k in keys] + [r"\addlinespace"]
    return out[:-1]


def sci(v):
    """3.12e-07 -> 3.1\\times10^{-7}; values of at least 1e-2 stay decimal."""
    if v >= 1e-2:
        return f"{v:.3f}"
    m, e = f"{v:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def main():
    rows = run_rows()
    cs = cells(rows)
    cell = lambda k, a: cs[(CASE_ID[k], a)]
    lab = lambda k: ROWS[k][0]
    npass = lambda rs: sum(r["passed"] == "True" for r in rs)
    n, R = len(KEYS), PLANNED
    done = {(k, a): complete(cell(k, a)) for k in KEYS for a in ARMS}
    print(f"{len(rows)} counted sessions, {sum(done.values())} of {len(done)} cells complete", file=sys.stderr)

    # --- pass counts ---
    def pc(k):
        c = [f"{npass(cell(k, a))}/{R}" if done[(k, a)] else f"{D}/{R}" for a in ARMS]
        tot = sum(npass(cell(k, a)) for a in ARMS) if all(done[(k, a)] for a in ARMS) else D
        return f"{lab(k)} & " + " & ".join(c) + f" & {tot}/{3 * R} \\\\"
    arm_tot = [sum(npass(cell(k, a)) for k in KEYS) if all(done[(k, a)] for k in KEYS) else D for a in ARMS]
    all_tot = sum(arm_tot) if D not in arm_tot else D
    write_table("pass_counts", [
        r"\begin{tabular}{l rrr r}", r"\toprule", r"case & bare & guided & planning & total \\", r"\midrule",
        *body(pc), r"\midrule",
        "all cases & " + " & ".join(f"{t}/{n * R}" for t in arm_tot) + f" & {all_tot}/{3 * n * R} \\\\",
        r"\bottomrule", r"\end{tabular}"], ME)

    # --- session time: median over all sessions of the cell, a session stopped at the limit counts at the limit ---
    # The count of sessions stopped at the limit (enforcement kill_denied) sits beside the median.
    atlim = lambda rs: sum(r["enforcement"] == "kill_denied" for r in rs)
    def wt(k):
        c, m = [], []
        for a in ARMS:
            rs = cell(k, a)
            lim = {int(float(r["session_max_seconds"])) for r in rs}
            assert lim <= {cap(META[k]) * 60}, (k, a, lim)
            c.append(f"{st.median(float(r['wall_sec']) for r in rs) / 60:.0f}" if done[(k, a)] else D)
            m.append(f"{atlim(rs)}" if done[(k, a)] else D)
        return f"{lab(k)} & {cap(META[k])} & " + " & ".join(c + m) + r" \\"
    lim_tot = [f"{sum(atlim(cell(k, a)) for k in KEYS)}" if all(done[(k, a)] for k in KEYS) else D for a in ARMS]
    write_table("wall_time", [
        r"\begin{tabular}{lr rrr rrr}", r"\toprule",
        r"& & \multicolumn{3}{c}{median minutes} & \multicolumn{3}{c}{sessions at the limit} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"case & limit & bare & guided & planning & bare & guided & planning \\", r"\midrule",
        *body(wt), r"\midrule",
        f"all cases, of {n * R} & & & & & " + " & ".join(lim_tot) + r" \\",
        r"\bottomrule", r"\end{tabular}"], ME)

    # --- cost: every session carries a cost. A session that ended by itself has the cost billed in its closing
    # message. A session that ran to the time limit has none, and runs.csv holds a transcript reconstruction with
    # an older formula that is about 1.6 times too high. For those sessions we take refit_usd of
    # results/sessions/cost_reconstruction_check.csv, rates fitted on this corpus's billed sessions, which
    # reproduce a billed cost to within about 10 percent.
    assert all(r["cost_usd"] for r in rows), "a counted session has no cost"
    with open(EXTRACT / "cost_reconstruction_check.csv", newline="") as f:
        refit = {r["session"]: float(r["refit_usd"]) for r in csv.DictReader(f)}
    nrec = sum(r["cost_source"] == "reconstructed" for r in rows)
    assert nrec == 27, f"expected 27 sessions without a billed cost, found {nrec}"
    one = lambda r: refit[r["session"]] if r["cost_source"] == "reconstructed" else float(r["cost_usd"])
    cost = lambda rs: [one(r) for r in rs]
    def ct(k):
        med = [f"{st.median(cost(cell(k, a))):.1f}" if done[(k, a)] else D for a in ARMS]
        pp = [f"{sum(cost(cell(k, a))) / npass(cell(k, a)):.1f}" if done[(k, a)] and npass(cell(k, a)) else D
              for a in ARMS]
        return f"{lab(k)} & " + " & ".join(med + pp) + r" \\"
    tot = []
    for a in ARMS:
        rs = [r for k in KEYS for r in cell(k, a)]
        full = all(done[(k, a)] for k in KEYS)
        tot.append((f"{sum(cost(rs)):.0f}" if full else D, f"{sum(cost(rs)) / npass(rs):.1f}" if full else D))
    write_table("cost", [
        r"\begin{tabular}{l rrr rrr}", r"\toprule",
        r"& \multicolumn{3}{c}{median \$ per run} & \multicolumn{3}{c}{\$ per passing run} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"case & bare & guided & planning & bare & guided & planning \\", r"\midrule",
        *body(ct), r"\midrule",
        f"all {n * R} runs, total & " + " & ".join([t[0] for t in tot] + [t[1] for t in tot]) + r" \\",
        r"\bottomrule", r"\end{tabular}"], ME)

    # --- median golden test set error over passing sessions, in the case's own metric ---
    def em(k):
        c = []
        for a in ARMS:
            v = [float(r["discrepancy"]) for r in cell(k, a) if r["passed"] == "True"]
            c.append(f"${sci(st.median(v))}$" if done[(k, a)] and v else D)
        return f"{lab(k)} & {gate(META[k])} & " + " & ".join(c) + r" \\"
    write_table("nrmse_median", [
        r"\begin{tabular}{llrrr}", r"\toprule", r"case & gate & bare & guided & planning \\", r"\midrule",
        *body(em), r"\bottomrule", r"\end{tabular}"], ME)


if __name__ == "__main__":
    main()
