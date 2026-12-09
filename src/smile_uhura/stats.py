"""Statistical framework: Friedman + Kendall's W, Conover-Friedman + Holm post hoc,
Wilcoxon signed-rank vs baseline(s), redundancy (tau/rho) against a primary metric, and
agreement with expert ratings.

Mirrors the framework described in the SMILE-UHURA paper: every
metric is its own family, tested on the combined cohort (all cases pooled across
datasets), with Holm correction within each family of pairwise comparisons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests


def pivot(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Case x Method matrix for one metric, dropping cases with any missing value.

    Rows are keyed by (Dataset, Case) whenever a Dataset column is present, so two
    datasets that happen to reuse a case ID are never merged into one row.
    """
    if "Dataset" not in df.columns:
        return df.pivot(index="Case", columns="Method", values=metric).dropna(axis=0, how="any")
    mat = df.pivot(index=["Dataset", "Case"], columns="Method", values=metric)
    # order rows by case ID first, so the case-level bootstrap draws the same cases
    # for a given seed as a case-only index would
    return mat.sort_index(level=["Case", "Dataset"]).dropna(axis=0, how="any")


def kendall_w(mat: pd.DataFrame, higher: bool) -> float:
    """Kendall's coefficient of concordance, the effect size of the Friedman test."""
    vals = mat.values if higher else -mat.values
    n, k = vals.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, vals)
    rs = ranks.sum(axis=0)
    return float(12 * ((rs - rs.mean()) ** 2).sum() / (n ** 2 * (k ** 3 - k)))


def run_metric(df: pd.DataFrame, metric: str, label: str, higher: bool, alpha: float = 0.05) -> dict:
    """Friedman omnibus + Kendall's W + Conover-Friedman/Holm post hoc for one metric."""
    mat = pivot(df, metric)
    vals = mat.values if higher else -mat.values
    chi2, p = stats.friedmanchisquare(*[vals[:, i] for i in range(vals.shape[1])])
    ranks = pd.Series(np.apply_along_axis(stats.rankdata, 1, -vals).mean(axis=0),
                       index=mat.columns)  # rank 1 = best
    signed = pd.DataFrame(vals, index=mat.index, columns=mat.columns)
    ph = sp.posthoc_conover_friedman(signed, p_adjust="holm")
    k = mat.shape[1]
    n_sig = int(np.triu(ph.values < alpha, 1).sum())
    med = mat.median()
    return {
        "metric": metric, "label": label, "higher_is_better": higher,
        "n_cases": int(mat.shape[0]), "n_methods": int(k),
        "friedman_chi2": float(chi2), "friedman_p": float(p),
        "kendall_W": kendall_w(mat, higher),
        "n_significant_pairs": n_sig, "n_possible_pairs": int(k * (k - 1) / 2),
        "frac_significant_pairs": n_sig / (k * (k - 1) / 2) if k > 1 else float("nan"),
        "best_method": ranks.idxmin(), "worst_method": ranks.idxmax(),
        "median_best": float(med.max() if higher else med.min()),
        "median_worst": float(med.min() if higher else med.max()),
        "median_spread": float(med.max() - med.min()),
        "_ranks": ranks, "_posthoc": ph, "_matrix": mat,
    }


def discriminative_power(df: pd.DataFrame, metrics: dict[str, tuple[str, bool, str]],
                          alpha: float = 0.05) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Run `run_metric` over every metric in the set; returns the summary table and
    the raw per-metric results (needed by plots.py for CD diagrams)."""
    results: dict[str, dict] = {}
    rows = []
    for metric, (label, higher, family) in metrics.items():
        if metric not in df.columns:
            continue
        r = run_metric(df, metric, label, higher, alpha=alpha)
        r["family"] = family
        results[metric] = r
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
    summary = pd.DataFrame(rows)
    return summary, results


def wilcoxon_vs_baseline(df: pd.DataFrame, baseline: str,
                          metrics: dict[str, tuple[str, bool, str]],
                          alpha: float = 0.05) -> pd.DataFrame:
    """Wilcoxon signed-rank of every method against `baseline`, Holm-corrected within metric."""
    rows = []
    for metric, (label, higher, _fam) in metrics.items():
        if metric not in df.columns:
            continue
        mat = pivot(df, metric)
        if baseline not in mat.columns:
            continue
        pvals, names, diffs = [], [], []
        for m in mat.columns:
            if m == baseline:
                continue
            a, b = mat[m].values, mat[baseline].values
            pvals.append(1.0 if np.allclose(a, b) else stats.wilcoxon(a, b).pvalue)
            names.append(m)
            diffs.append(float(np.median(a - b)))
        if not names:
            continue
        adj = multipletests(pvals, method="holm")[1]
        for m, p, pa, d in zip(names, pvals, adj, diffs):
            better = (d > 0) if higher else (d < 0)
            rows.append({"metric": metric, "label": label, "baseline": baseline,
                         "method": m, "median_difference": d,
                         "direction": "better" if better else "worse",
                         "p_raw": p, "p_holm": pa, "significant": bool(pa < alpha)})
    return pd.DataFrame(rows)


def bootstrap_tau(mat_a: pd.DataFrame, mat_b: pd.DataFrame, higher_a: bool, higher_b: bool,
                   n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Kendall tau between the two induced method rankings, bootstrapped over cases."""
    rng = np.random.default_rng(seed)
    cases = mat_a.index.intersection(mat_b.index)
    A = mat_a.loc[cases].values * (1 if higher_a else -1)
    B = mat_b.loc[cases].values * (1 if higher_b else -1)
    n = len(cases)
    taus = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ra = np.apply_along_axis(stats.rankdata, 1, -A[idx]).mean(axis=0)
        rb = np.apply_along_axis(stats.rankdata, 1, -B[idx]).mean(axis=0)
        taus.append(stats.kendalltau(ra, rb).statistic)
    taus = np.array(taus)
    ra = np.apply_along_axis(stats.rankdata, 1, -A).mean(axis=0)
    rb = np.apply_along_axis(stats.rankdata, 1, -B).mean(axis=0)
    return (float(stats.kendalltau(ra, rb).statistic),
            float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5)))


def redundancy(results: dict[str, dict]) -> pd.DataFrame:
    """Within-case Spearman rank correlation between every pair of metrics.

    Metrics are rank-flipped first (lower-is-better -> negated) so agreement is
    always positive.
    """
    ranked = {}
    for metric, r in results.items():
        v = r["_matrix"].values * (1 if r["higher_is_better"] else -1)
        ranked[metric] = np.apply_along_axis(stats.rankdata, 1, v).ravel()
    return pd.DataFrame(ranked).corr(method="spearman")


def complementarity_vs_primary(results: dict[str, dict], primary: str,
                                within_case: pd.DataFrame,
                                n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Kendall tau (bootstrapped) and within-case Spearman rho of every metric vs `primary`."""
    if primary not in results:
        raise ValueError(f"primary metric {primary!r} not among the computed results")
    base = results[primary]
    rows = []
    for metric, r in results.items():
        tau, lo, hi = bootstrap_tau(base["_matrix"], r["_matrix"],
                                     base["higher_is_better"], r["higher_is_better"],
                                     n_boot=n_boot, seed=seed)
        rows.append({"metric": metric, "label": r["label"], "family": r["family"],
                     f"kendall_tau_vs_{primary}": tau, "tau_boot_lo": lo, "tau_boot_hi": hi,
                     f"within_case_spearman_vs_{primary}": float(within_case.loc[metric, primary])})
    return pd.DataFrame(rows)


def expert_correlation(df: pd.DataFrame, ratings: pd.DataFrame,
                        metrics: dict[str, tuple[str, bool, str]],
                        alpha: float = 0.05) -> pd.DataFrame:
    """Spearman correlation between each metric's per-method median and an expert rating.

    `ratings` has columns Dataset, Method and one numeric column per rating criterion
    (for example Q1, Q2), holding each method's median rating on that dataset. The
    correlation is computed across methods, separately per dataset and criterion.
    Lower-is-better metrics are sign-flipped first, so a positive rho always means
    agreement with the experts. p-values are Holm-corrected over the metrics within
    each (dataset, criterion) column.
    """
    criteria = [c for c in ratings.columns if c not in ("Dataset", "Method")]
    cols = [m for m in metrics if m in df.columns]
    rows = []
    for dataset, sub in df.groupby("Dataset"):
        rated = ratings[ratings["Dataset"] == dataset].set_index("Method")
        if rated.empty:
            continue
        med = sub.groupby("Method")[cols].median()
        common = med.index.intersection(rated.index)
        for crit in criteria:
            block = []
            for metric in cols:
                label, higher, _fam = metrics[metric]
                x = med.loc[common, metric] * (1 if higher else -1)
                rho, p = stats.spearmanr(x, rated.loc[common, crit])
                block.append({"dataset": dataset, "criterion": crit, "metric": metric,
                              "label": label, "n_methods": int(len(common)),
                              "rho": float(rho), "p_raw": float(p)})
            adj = multipletests([b["p_raw"] for b in block], method="holm")[1]
            for b, pa in zip(block, adj):
                rows.append({**b, "p_holm": float(pa), "significant": bool(pa < alpha)})
    return pd.DataFrame(rows)


def summarise_ratings(ratings: pd.DataFrame, volumes: set[tuple[str, str]] | None = None,
                      gate: dict[str, str] | None = None) -> pd.DataFrame:
    """Per-method median expert rating from individual ratings.

    `ratings` has one row per rater, volume and method: columns Dataset, Volume, Method,
    Rater and one numeric column per criterion. For each volume and method the raters'
    scores are averaged, then the median over volumes is taken per dataset and method.

    Only volumes rated for every method are used. `volumes` optionally restricts this
    further to a set of (Dataset, Volume) pairs, for example the volumes that have a
    reference segmentation. `gate` maps a criterion to another one that overrides it:
    {"Q1": "Q2"} sets a rater's Q1 to 0 wherever that rater gave Q2 = 0.
    """
    ratings = ratings.copy()
    criteria = [c for c in ratings.columns if c not in ("Dataset", "Volume", "Method", "Rater")]
    for target, source in (gate or {}).items():
        ratings.loc[ratings[source] == 0, target] = 0
    n_methods = ratings["Method"].nunique()
    complete = ratings.groupby(["Dataset", "Volume"])["Method"].nunique() == n_methods
    keep = set(complete[complete].index)
    if volumes is not None:
        keep &= set(volumes)
    ratings = ratings[[k in keep for k in zip(ratings["Dataset"], ratings["Volume"])]]
    per_volume = ratings.groupby(["Dataset", "Volume", "Method"])[criteria].mean()
    return per_volume.groupby(["Dataset", "Method"]).median().reset_index()
