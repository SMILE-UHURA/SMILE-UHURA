"""Config schema for the pipeline: datasets, method naming, statistics and plot style.

Config is plain YAML; see configs/example.yaml and configs/reproduce_paper.yaml. No
folder layout is assumed: every dataset names its ground-truth directory, its
predictions root (one sub-folder per method) and how folder names map to display
names. Relative paths are resolved against the folder of the YAML file, and
environment variables such as ${SMILE_UHURA_DATA} are expanded.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DatasetConfig:
    name: str                     # display name, e.g. "Open" or "Secret"
    gt_dir: Path                  # one NIfTI file per case: gt_dir/<case>.nii[.gz]
    pred_root: Path               # pred_root/<method_folder>/<case>.nii[.gz]
    method_map: dict[str, str] = field(default_factory=dict)  # folder name -> display name
    case_insensitive_aliasing: bool = True  # merge folders whose display names differ only by case


@dataclass
class PlotStyle:
    figsize_cd: tuple[float, float] = (9.5, 4.2)
    figsize_bar: tuple[float, float] = (8.0, 6.0)
    figsize_heatmap: tuple[float, float] = (9.0, 8.0)
    figsize_box: tuple[float, float] = (7.0, 6.0)
    dpi: int = 200
    font_size: int = 10
    palette: str = "tab10"          # colormap for metric families
    box_palette: str = "tab20"      # colormap for methods in the box plots
    box_limits: dict[str, float] = field(default_factory=dict)  # metric -> axis cap for "limited" box plots
    style: str | None = None        # optional matplotlib style name or sheet


@dataclass
class PipelineConfig:
    datasets: list[DatasetConfig]
    out_dir: Path
    baselines: list[str] = field(default_factory=list)   # display method names
    metric_set: str = "consolidated"
    plot_style: PlotStyle = field(default_factory=PlotStyle)
    alpha: float = 0.05
    n_bootstrap: int = 2000
    random_seed: int = 0
    method_order: list[str] = field(default_factory=list)  # display order in plots; default: baselines first
    percase_csv: Path | None = None       # use this metrics CSV instead of out_dir/metrics_percase.csv
    expert_ratings: Path | None = None    # optional CSV of median ratings or of individual ratings
    expert_rating_gate: dict[str, str] = field(default_factory=dict)  # e.g. {Q1: Q2}: Q1 = 0 where Q2 = 0


def safe_name(name: str) -> str:
    """A dataset or method name made safe for use inside an output file name."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", str(name)).strip("._") or "unnamed"


def _resolve(base: Path, value: str) -> Path:
    p = Path(os.path.expandvars(str(value)))
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent

    datasets = [
        DatasetConfig(
            name=d["name"],
            gt_dir=_resolve(base, d["gt_dir"]),
            pred_root=_resolve(base, d["pred_root"]),
            method_map=d.get("method_map") or {},
            case_insensitive_aliasing=d.get("case_insensitive_aliasing", True),
        )
        for d in raw.get("datasets") or []
    ]

    plot_style = PlotStyle(**(raw.get("plot_style") or {}))

    def optional_path(key: str) -> Path | None:
        return _resolve(base, raw[key]) if raw.get(key) else None

    return PipelineConfig(
        datasets=datasets,
        out_dir=_resolve(base, raw.get("out_dir", "smile_uhura_outputs")),
        baselines=raw.get("baselines") or [],
        metric_set=raw.get("metric_set", "consolidated"),
        plot_style=plot_style,
        alpha=float(raw.get("alpha", 0.05)),
        n_bootstrap=int(raw.get("n_bootstrap", 2000)),
        random_seed=int(raw.get("random_seed", 0)),
        method_order=raw.get("method_order") or [],
        percase_csv=optional_path("percase_csv"),
        expert_ratings=optional_path("expert_ratings"),
        expert_rating_gate=raw.get("expert_rating_gate") or {},
    )
