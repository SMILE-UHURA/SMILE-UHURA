"""Figures: per-method box plots, critical difference diagrams, the discriminative-power
bar chart and the metric redundancy heatmap.

The defaults follow the manuscript's figures; every visual setting is exposed through
`smile_uhura.config.PlotStyle`, so the figures can be restyled without touching
this module.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp

from .config import PlotStyle

FAMILY_COLORS = {
    "overlap": "#4c72b0", "boundary": "#dd8452", "centreline": "#55a868",
    "calibre": "#c44e52", "branch": "#8172b3", "topology": "#937860",
    "information": "#da8bc3", "sensitivity": "#8c8c8c",
}


def _apply(style: PlotStyle) -> None:
    if style.style:
        plt.style.use(style.style)
    matplotlib.rcParams["font.size"] = style.font_size


def _save(fig, out_path: Path, style: PlotStyle) -> None:
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=style.dpi)
    plt.close(fig)


def box_plot(df: pd.DataFrame, metric: str, label: str, higher: bool, order: list[str],
             out_path: Path, style: PlotStyle, reference: str | None = None,
             limit: float | None = None) -> None:
    """Horizontal box plot of one metric, one box per method, in `order` (top to bottom).

    `reference` draws a red dashed line at that method's median (the manuscript uses
    the better-performing baseline). `limit` caps the value axis, so that a few extreme
    methods do not hide the differences between the rest.
    """
    _apply(style)
    order = [m for m in order if m in set(df["Method"])]
    data = [df.loc[df["Method"] == m, metric].dropna().values for m in order]
    colours = plt.get_cmap(style.box_palette)(np.arange(len(order)) % 20)
    fig, ax = plt.subplots(figsize=style.figsize_box)
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6,
                    medianprops={"color": "black", "linewidth": 1.4},
                    flierprops={"marker": ".", "markersize": 4})
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.85)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.invert_yaxis()
    if reference is not None and reference in order:
        ax.axvline(float(np.median(data[order.index(reference)])),
                   color="red", linestyle="--", linewidth=1.5)
    if limit is not None:
        ax.set_xlim(0 if not higher else None, limit)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(label)
    ax.set_ylabel("Method")
    ax.set_title(label)
    _save(fig, out_path, style)


def cd_diagram(ranks: pd.Series, posthoc: pd.DataFrame, label: str, out_path: Path,
               style: PlotStyle, n_cases: int) -> None:
    _apply(style)
    fig, ax = plt.subplots(figsize=style.figsize_cd)
    sp.critical_difference_diagram(ranks, posthoc, ax=ax,
                                   label_fmt_left="{label} ({rank:.2f})  ",
                                   label_fmt_right="  ({rank:.2f}) {label}")
    ax.set_title(f"Critical difference diagram - {label}\n"
                 f"Conover-Friedman post hoc, Holm-corrected, "
                 f"{posthoc.shape[0]} methods, N = {n_cases} cases", fontsize=style.font_size)
    _save(fig, out_path, style)


def discriminative_power_bar(summary: pd.DataFrame, out_path: Path, style: PlotStyle) -> None:
    """Kendall's W per metric, coloured by family, annotated with the number of
    significantly different method pairs."""
    _apply(style)
    ordered = summary.sort_values("kendall_W", ascending=True)
    colours = [FAMILY_COLORS.get(f, "#8c8c8c") for f in ordered["family"]]
    fig, ax = plt.subplots(figsize=style.figsize_bar)
    ax.barh(ordered["label"], ordered["kendall_W"], color=colours, edgecolor="black", linewidth=0.5)
    for i, (_, r) in enumerate(ordered.iterrows()):
        ax.text(r["kendall_W"] + 0.005, i,
                f"{r['kendall_W']:.3f} ({int(r['n_significant_pairs'])}/{int(r['n_possible_pairs'])})",
                va="center", fontsize=style.font_size - 3)
    families = list(dict.fromkeys(ordered["family"]))
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS.get(f, "#8c8c8c")) for f in families],
              [f.capitalize() for f in families], title="Metric family",
              loc="lower right", fontsize=style.font_size - 3)
    ax.set_xlim(0, min(1.0, ordered["kendall_W"].max() * 1.25))
    ax.set_xlabel("Kendall's $W$ (Friedman effect size)")
    n_methods, n_cases = int(ordered["n_methods"].max()), int(ordered["n_cases"].max())
    ax.set_title(f"Discriminative power of each metric\n"
                 f"({n_methods} methods, $N$ = {n_cases} cases)")
    _save(fig, out_path, style)


def redundancy_heatmap(corr: pd.DataFrame, labels: list[str], out_path: Path,
                       style: PlotStyle) -> None:
    _apply(style)
    fig, ax = plt.subplots(figsize=style.figsize_heatmap)
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    if len(labels) <= 15:
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if abs(v) > 0.6 else "black", fontsize=style.font_size - 4)
    fig.colorbar(im, ax=ax, label="within-case Spearman rho")
    ax.set_title("Metric redundancy (within-case rank correlation)")
    _save(fig, out_path, style)
