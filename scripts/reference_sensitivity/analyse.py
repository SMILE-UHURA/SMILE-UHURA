"""Summarise the reference-perturbation sensitivity analysis (output of compute.py).

Checks that the 'original' condition reproduces the published per-case metrics, then
measures how much the method ranking changes under each perturbed reference: Kendall's
tau between the mean-rank orderings and the largest change in rank position, for the
seven-metric consolidated set and for the five challenge metrics, plus the per-metric tau.
Writes three LaTeX table bodies (rows only) to --out:

  tab_sens_main.tex     reference size ratio, tau and largest shift per perturbation
  tab_sens_metric.tex   per-metric tau of the method ranking (seven-metric set)
  tab_sens_pos.tex      rank position of every method under each condition

Example (uses the published per-case results shipped in paper_results/):

  python scripts/reference_sensitivity/analyse.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
SEVEN = {"Dice": 1, "bAVD": -1, "clDice": 1, "clPrecision": 1, "clRecall_r_le1": 1,
         "BranchRecall_50": 1, "BettiErr1": -1}
FIVE = {"Dice": 1, "Jaccard": 1, "VolSim": 1, "MI": 1, "bAVD": -1}
CONDITIONS = ["original", "consensus50", "consensus67", "dilated1", "opened"]
LABELS = {"original": "Original",
          "consensus50": "Consensus-augmented ($\\geq 9$/18)",
          "consensus67": "Consensus-augmented ($\\geq 12$/18)",
          "dilated1": "Dilated by one voxel",
          "opened": "Morphologically opened"}


def mean_ranks(df: pd.DataFrame, metrics: dict[str, int]) -> tuple[pd.DataFrame, pd.Series]:
    """Per-method mean rank on each metric (rank 1 = best within each case), and their mean."""
    case = df["Dataset"] + "/" + df["Case"]
    ranks = pd.DataFrame({k: df.groupby(case)[k].rank(ascending=(s < 0)) for k, s in metrics.items()})
    ranks["Method"] = df["Method"].values
    per = ranks.groupby("Method")[list(metrics)].mean()
    return per, per.mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=ROOT / "paper_results" / "reference_sensitivity",
                    help="folder of per-case CSVs written by compute.py")
    ap.add_argument("--published", type=Path, default=ROOT / "paper_results" / "metrics_percase.csv",
                    help="per-case metrics of the main analysis, for the consistency check")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "reference_sensitivity")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    o = pd.concat(pd.read_csv(f) for f in sorted(args.results.glob("*.csv")))
    print("cases:", o.groupby(["Dataset", "Case"]).ngroups)

    # 1. the unperturbed condition must reproduce the main analysis
    pub = pd.read_csv(args.published)
    j = o[o.Condition == "original"].merge(pub, on=["Dataset", "Case", "Method"],
                                           suffixes=("", "_pub"), validate="one_to_one")
    print("validated case-method pairs:", len(j))
    for k in list(SEVEN) + ["Jaccard", "VolSim", "MI"]:
        print(f"  {k:16s} max |difference| = {np.nanmax(np.abs(j[k] - j[k + '_pub'])):.2e}")

    # 2. ranking stability per condition
    sub = {c: o[o.Condition == c].reset_index(drop=True) for c in CONDITIONS}
    size = o.groupby(["Condition", "Dataset", "Case"]).n_gt.first().unstack(["Dataset", "Case"])
    rel = size.div(size.loc["original"])
    res = {}
    for lab, metrics in [("7", SEVEN), ("5", FIVE)]:
        _, mr0 = mean_ranks(sub["original"], metrics)
        pos0 = mr0.rank(method="min")
        for c in CONDITIONS:
            _, mr = mean_ranks(sub[c], metrics)
            pos = mr.rank(method="min").loc[pos0.index]
            shift = (pos - pos0).abs()
            res[(lab, c)] = dict(tau=kendalltau(mr0, mr.loc[mr0.index])[0], shift=int(shift.max()),
                                 who=shift.idxmax() if shift.max() else "", pos=pos,
                                 top=list(mr.nsmallest(3).index), bottom=list(mr.nlargest(3).index))
    summary = pd.DataFrame([dict(set={"7": "seven-metric", "5": "challenge-5"}[lab], condition=c,
                                 tau=round(r["tau"], 3), max_shift=r["shift"], moved_most=r["who"],
                                 top3=", ".join(r["top"]), bottom3=", ".join(r["bottom"]))
                            for (lab, c), r in res.items()])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(summary.to_string(index=False))
    summary.to_csv(args.out / "ranking_stability.csv", index=False)

    rows = []
    for c in CONDITIONS[1:]:
        r7, r5 = res[("7", c)], res[("5", c)]
        rows.append(f"  {LABELS[c]} & {rel.loc[c].median():.2f} & {r7['tau']:.2f} & {r7['shift']} & "
                    f"{r5['tau']:.2f} & {r5['shift']} \\\\")
    (args.out / "tab_sens_main.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    p0, _ = mean_ranks(sub["original"], SEVEN)
    rows = []
    for c in CONDITIONS[1:]:
        p1, _ = mean_ranks(sub[c], SEVEN)
        rows.append(f"  {LABELS[c]} & "
                    + " & ".join(f"{kendalltau(p0[k], p1.loc[p0.index, k])[0]:.2f}" for k in SEVEN)
                    + " \\\\")
    (args.out / "tab_sens_metric.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    positions = pd.DataFrame({c: res[("7", c)]["pos"] for c in CONDITIONS}).sort_values("original")
    rows = [f"  {m.replace('_', chr(92) + '_')} & {int(r['original'])} & "
            + " & ".join(str(int(r[c])) for c in CONDITIONS[1:]) + " \\\\"
            for m, r in positions.iterrows()]
    (args.out / "tab_sens_pos.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print("\nreference size relative to the original (median over cases):")
    print(rel.median(axis=1).round(2).to_string())
    print(f"\ntables written to {args.out}")


if __name__ == "__main__":
    main()
