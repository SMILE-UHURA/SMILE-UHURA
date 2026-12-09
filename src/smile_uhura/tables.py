"""CSV summary tables and drop-in LaTeX table emitters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import safe_name
from .metric_sets import ALL_METRICS

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}"}


def tex(text) -> str:
    """Escape LaTeX special characters in a method, metric or dataset name."""
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in str(text))


def summary_tables(df: pd.DataFrame, cols: list[str], out_dir: Path,
                    scopes: dict[str, pd.DataFrame] | None = None) -> None:
    """Write per-method median/IQR and mean/SD CSVs for each scope (default: per Dataset + combined)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if scopes is None:
        scopes = {"AllCases": df}
        for name, sub in df.groupby("Dataset"):
            scopes[safe_name(name)] = sub
    for scope, sub in scopes.items():
        cols_present = [c for c in cols if c in sub.columns]
        med = sub.groupby("Method")[cols_present].median()
        q1 = sub.groupby("Method")[cols_present].quantile(0.25)
        q3 = sub.groupby("Method")[cols_present].quantile(0.75)
        pd.concat({"median": med, "q1": q1, "q3": q3}, axis=1).to_csv(
            out_dir / f"per_method_median_iqr_{scope}.csv")
        sub.groupby("Method")[cols_present].agg(["mean", "std"]).to_csv(
            out_dir / f"per_method_mean_sd_{scope}.csv")


def _fmt(med: float, iqr: float, dec: int) -> str:
    if not np.isfinite(med):
        return "--"
    return f"{med:.{dec}f} $\\pm$ {iqr:.{dec}f}"


def _decimals(metric: str) -> int:
    return 0 if metric in ("beta0_err",) else (2 if metric in ("BettiErr0", "BettiErr1") else 3)


def latex_metric_table(df: pd.DataFrame, cols: list[str], caption: str, label: str,
                        order_by: str, higher: bool = True) -> str:
    """One drop-in LaTeX table, methods ordered by `order_by`, columns = `cols`."""
    cols = [c for c in cols if c in df.columns]
    med = df.groupby("Method").median(numeric_only=True)
    q1 = df.groupby("Method").quantile(0.25, numeric_only=True)
    q3 = df.groupby("Method").quantile(0.75, numeric_only=True)
    idx = med[order_by].sort_values(ascending=not higher).index
    header = " & ".join(tex(ALL_METRICS.get(c, (c, True, ""))[0]) for c in cols)
    lines = ["\\begin{table*}[!htbp]", "\\centering", "\\footnotesize",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "  \\toprule",
             f"  Method & {header} \\\\", "  \\midrule"]
    for m in idx:
        cells = [_fmt(med.loc[m, c], q3.loc[m, c] - q1.loc[m, c], _decimals(c)) for c in cols]
        lines.append(f"  {tex(m)} & " + " & ".join(cells) + " \\\\")
    lines += ["  \\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def latex_discriminative_power(summary: pd.DataFrame) -> str:
    lines = ["\\begin{table}[!htbp]", "\\centering", "\\footnotesize",
             "\\caption{Discriminative power of each evaluation metric (Friedman "
             "omnibus test and Kendall's $W$ effect size; Sig.\\ pairs is out of "
             "the Conover-Friedman post hoc test with Holm correction).}",
             "\\label{tab:metric_discriminative_power}",
             "\\begin{tabular}{lrrlrr}", "  \\toprule",
             "  Metric & $\\chi^2$ & df & $p$-value & $W$ & Sig.\\ pairs \\\\", "  \\midrule"]
    for _, r in summary.iterrows():
        lines.append(f"  {tex(r['label'])} & {r['friedman_chi2']:.2f} & "
                      f"{int(r['n_methods'] - 1)} & {r['friedman_p']:.2e} & "
                      f"{r['kendall_W']:.3f} & {int(r['n_significant_pairs'])}/"
                      f"{int(r['n_possible_pairs'])} \\\\")
    lines += ["  \\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def write_all_tables(df: pd.DataFrame, metrics: dict[str, tuple[str, bool, str]],
                      discriminative_summary: pd.DataFrame, out_dir: Path,
                      order_by: str) -> None:
    """Write CSV summaries and drop-in LaTeX tables for the chosen metric set."""
    tables_dir = out_dir / "tables"
    tex_dir = tables_dir / "tex"
    tex_dir.mkdir(parents=True, exist_ok=True)
    cols = list(metrics.keys())
    summary_tables(df, cols, tables_dir)

    scopes = {"AllCases": (df, "combined cohort")}
    for name, sub in df.groupby("Dataset"):
        scopes[safe_name(name)] = (sub, f"{tex(name)} dataset")
    for scope, (sub, desc) in scopes.items():
        higher = metrics.get(order_by, (order_by, True, ""))[1]
        table = latex_metric_table(
            sub, cols,
            f"Evaluation metrics on the {desc}, reported as median $\\pm$ interquartile "
            f"range. Methods are ordered by median {tex(order_by)}.",
            f"tab:metrics_{scope}", order_by=order_by, higher=higher)
        (tex_dir / f"metrics_{scope}.tex").write_text(table, encoding="utf-8")

    (tex_dir / "metric_discriminative_power.tex").write_text(
        latex_discriminative_power(discriminative_summary), encoding="utf-8")


def latex_expert_correlation(expert: pd.DataFrame) -> str:
    """Drop-in LaTeX table of `stats.expert_correlation` (bold = Holm-significant)."""
    columns = list(dict.fromkeys(zip(expert["dataset"], expert["criterion"])))
    datasets = list(dict.fromkeys(d for d, _ in columns))
    head1 = " & ".join(
        f"\\multicolumn{{{sum(d == x for x, _ in columns)}}}{{c}}{{\\textit{{{tex(d)}}}}}"
        for d in datasets)
    head2 = " & ".join(f"$\\rho$ vs {tex(c)}" for _, c in columns)
    lines = ["\\begin{table*}[!htbp]", "\\centering", "\\footnotesize",
             "\\caption{Spearman rank correlation between each metric's per-method median and "
             "the median expert rating, per dataset. Lower-is-better metrics were sign-flipped; "
             "$p$-values are Holm-corrected over the metrics within each column; bold indicates "
             "significance.}",
             "\\label{tab:metric_expert_correlation}",
             "\\begin{tabular}{l" + "c" * len(columns) + "}", "  \\toprule",
             f"  & {head1} \\\\", f"  Metric & {head2} \\\\", "  \\midrule"]
    for metric in dict.fromkeys(expert["metric"]):
        sub = expert[expert["metric"] == metric].set_index(["dataset", "criterion"])
        cells = []
        for key in columns:
            r = sub.loc[key]
            cell = f"{r['rho']:.3f}"
            cells.append(f"\\textbf{{{cell}}}" if r["significant"] else cell)
        lines.append(f"  {tex(sub['label'].iloc[0])} & " + " & ".join(cells) + " \\\\")
    lines += ["  \\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)
