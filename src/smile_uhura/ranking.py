"""Consolidated benchmarking / ranking table: mean of per-metric mean ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .stats import pivot


def method_ranks(df: pd.DataFrame, metrics: dict[str, tuple[str, bool, str]]) -> pd.DataFrame:
    """Per-metric mean rank of every method (rank 1 = best), one column per metric.

    Methods are ranked within each case, and the ranks are averaged over cases.
    """
    cols = {}
    for metric, (_label, higher, _fam) in metrics.items():
        if metric not in df.columns:
            continue
        mat = pivot(df, metric)
        vals = mat.values if higher else -mat.values
        cols[metric] = pd.Series(np.apply_along_axis(stats.rankdata, 1, -vals).mean(axis=0),
                                 index=mat.columns)
    return pd.DataFrame(cols)


def consolidated_ranking(df: pd.DataFrame, metrics: dict[str, tuple[str, bool, str]]) -> pd.DataFrame:
    """Mean rank across all axes of the chosen metric set, methods sorted best first."""
    ranks = method_ranks(df, metrics)
    out = ranks.copy()
    out["MeanRank"] = ranks.mean(axis=1)
    return out.sort_values("MeanRank")
