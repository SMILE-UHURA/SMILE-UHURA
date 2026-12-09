"""End-to-end orchestration: metrics -> statistics -> tables -> figures -> ranking.

Each stage can also be invoked on its own (see cli.py); `run_all` chains them, with
the outputs of each stage feeding the next.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import PipelineConfig, safe_name
from .metric_sets import metric_set
from .plots import box_plot, cd_diagram, discriminative_power_bar, redundancy_heatmap
from .ranking import consolidated_ranking
from .runner import PERCASE_CSV_NAME, run_metrics
from .stats import (complementarity_vs_primary, discriminative_power, expert_correlation,
                    summarise_ratings,
                    redundancy, wilcoxon_vs_baseline)
from .tables import latex_expert_correlation, write_all_tables


def load_percase(cfg: PipelineConfig) -> pd.DataFrame:
    return pd.read_csv(cfg.percase_csv or cfg.out_dir / PERCASE_CSV_NAME)


def method_order(cfg: PipelineConfig, df: pd.DataFrame) -> list[str]:
    """Display order for plots: `method_order` if given, else baselines then the rest
    alphabetically. Methods missing from the order are appended at the end."""
    present = list(dict.fromkeys(df["Method"]))
    rest = sorted((m for m in present if m not in cfg.baselines), key=str.lower)
    order = cfg.method_order or (cfg.baselines + rest)
    order = [m for m in order if m in present]
    return order + [m for m in present if m not in order]


def best_baseline(df: pd.DataFrame, baselines: list[str], metric: str, higher: bool) -> str | None:
    """The baseline with the best median on `metric` (pooled over all cases)."""
    med = df[df["Method"].isin(baselines)].groupby("Method")[metric].median().dropna()
    if med.empty:
        return None
    return med.idxmax() if higher else med.idxmin()


def write_box_plots(cfg: PipelineConfig, df: pd.DataFrame, metrics: dict) -> None:
    plots_dir = cfg.out_dir / "plots" / "box"
    order = method_order(cfg, df)
    scopes = {"AllCases": df, **{safe_name(n): sub for n, sub in df.groupby("Dataset")}}
    for metric, (label, higher, _fam) in metrics.items():
        if metric not in df.columns:
            continue
        for scope, sub in scopes.items():
            ref = best_baseline(sub, cfg.baselines, metric, higher)
            box_plot(sub, metric, label, higher, order, plots_dir / f"{scope}_box_{metric}",
                     cfg.plot_style, reference=ref)
            limit = cfg.plot_style.box_limits.get(metric)
            if limit is not None:
                box_plot(sub, metric, label, higher, order,
                         plots_dir / f"{scope}_limited_box_{metric}",
                         cfg.plot_style, reference=ref, limit=limit)


def run_stats_tables_plots(cfg: PipelineConfig, df: pd.DataFrame | None = None) -> dict:
    """Run statistics, tables and figures for `cfg.metric_set` on an already computed
    per-case metrics table (loaded from disk if not supplied)."""
    df = df if df is not None else load_percase(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = metric_set(cfg.metric_set)
    primary = "Dice" if "Dice" in metrics else next(iter(metrics))

    summary, results = discriminative_power(df, metrics, alpha=cfg.alpha)
    summary.to_csv(cfg.out_dir / "metric_discriminative_power.csv", index=False)

    ranks_df = pd.DataFrame({m: r["_ranks"] for m, r in results.items()})
    ranks_df.to_csv(cfg.out_dir / "method_average_ranks.csv")

    within = redundancy(results)
    within.to_csv(cfg.out_dir / "within_case_rank_correlation.csv")

    comp = complementarity_vs_primary(results, primary, within,
                                      n_boot=cfg.n_bootstrap, seed=cfg.random_seed)
    comp.to_csv(cfg.out_dir / f"complementarity_vs_{primary}.csv", index=False)

    tables_dir = cfg.out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for metric, r in results.items():
        r["_posthoc"].to_csv(tables_dir / f"conover_pvalues_{metric}.csv")
    for baseline in cfg.baselines:
        w = wilcoxon_vs_baseline(df, baseline, metrics, alpha=cfg.alpha)
        safe = safe_name(baseline)
        w.to_csv(tables_dir / f"wilcoxon_vs_{safe}.csv", index=False)

    write_all_tables(df, metrics, summary, cfg.out_dir, order_by=primary)

    expert = None
    if cfg.expert_ratings is not None:
        ratings = pd.read_csv(cfg.expert_ratings)
        if "Rater" in ratings.columns:
            # individual ratings: correlate on the volumes that have a reference (and so
            # metric values), and also on every rated volume
            with_reference = set(zip(df["Dataset"], df["Case"]))
            summaries = {
                "": summarise_ratings(ratings, with_reference, cfg.expert_rating_gate),
                "_all_rated": summarise_ratings(ratings, None, cfg.expert_rating_gate),
            }
        else:
            summaries = {"": ratings}   # already per-method median ratings
        for suffix, summary_ratings in summaries.items():
            table = expert_correlation(df, summary_ratings, metrics, alpha=cfg.alpha)
            summary_ratings.to_csv(tables_dir / f"expert_ratings_median{suffix}.csv", index=False)
            table.to_csv(tables_dir / f"metric_expert_correlation{suffix}.csv", index=False)
            (tables_dir / "tex" / f"metric_expert_correlation{suffix}.tex").write_text(
                latex_expert_correlation(table), encoding="utf-8")
            expert = table if expert is None else expert

    plots_dir = cfg.out_dir / "plots"
    for metric, r in results.items():
        cd_diagram(r["_ranks"], r["_posthoc"], r["label"], plots_dir / f"cd_{metric}",
                   cfg.plot_style, n_cases=r["n_cases"])
    discriminative_power_bar(summary, plots_dir / "metric_discriminative_power", cfg.plot_style)
    redundancy_heatmap(within, [results[m]["label"] for m in within.columns],
                       plots_dir / "metric_rank_correlation", cfg.plot_style)
    write_box_plots(cfg, df, metrics)

    ranking = consolidated_ranking(df, metrics)
    ranking.to_csv(cfg.out_dir / "consolidated_ranking.csv")

    run_info = {"metric_set": cfg.metric_set, "metrics": list(metrics),
                "primary_metric": primary, "baselines": cfg.baselines, "alpha": cfg.alpha,
                "n_cases": int(len(df[["Dataset", "Case"]].drop_duplicates())),
                "n_methods": int(df["Method"].nunique())}
    (cfg.out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    return {"discriminative_power": summary, "complementarity": comp,
            "redundancy": within, "ranking": ranking, "expert_correlation": expert,
            "run_info": run_info}


def run_all(cfg: PipelineConfig) -> dict:
    """Compute metrics (resumable), then run statistics, tables and figures."""
    return run_stats_tables_plots(cfg, pd.read_csv(run_metrics(cfg)))
