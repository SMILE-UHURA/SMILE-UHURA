"""Command-line interface: `smile-uhura <command> --config config.yaml [...]`."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import load_config
from .metric_sets import SETS
from .pipeline import load_percase, run_all, run_stats_tables_plots
from .ranking import consolidated_ranking
from .runner import run_metrics

app = typer.Typer(add_completion=False, help="SMILE-UHURA vessel-segmentation evaluation pipeline.")

MetricSetOpt = typer.Option("consolidated", "--metric-set", help=f"one of {list(SETS)}")
ConfigOpt = typer.Option(..., "--config", exists=True, help="path to a pipeline YAML config")
OutOpt = typer.Option(None, "--out", help="override the config's out_dir")


def _load(config: Path, metric_set: str, out: Optional[Path]):
    cfg = load_config(config)
    cfg.metric_set = metric_set
    if out is not None:
        cfg.out_dir = Path(out)
    return cfg


@app.command()
def run(config: Path = ConfigOpt, metric_set: str = MetricSetOpt, out: Optional[Path] = OutOpt):
    """Full pipeline: metrics -> stats -> tables -> plots -> ranking."""
    cfg = _load(config, metric_set, out)
    run_all(cfg)
    typer.echo(f"done. outputs in {cfg.out_dir}")


@app.command()
def metrics(config: Path = ConfigOpt, out: Optional[Path] = OutOpt):
    """Only compute the per-case-method metrics CSV (resumable)."""
    cfg = _load(config, "consolidated", out)
    path = run_metrics(cfg)
    typer.echo(f"wrote {path}")


@app.command()
def stats(config: Path = ConfigOpt, metric_set: str = MetricSetOpt, out: Optional[Path] = OutOpt):
    """Statistics + tables + plots, reusing an already-computed metrics CSV."""
    cfg = _load(config, metric_set, out)
    run_stats_tables_plots(cfg)
    typer.echo(f"done. outputs in {cfg.out_dir}")


@app.command()
def rank(config: Path = ConfigOpt, metric_set: str = MetricSetOpt, out: Optional[Path] = OutOpt):
    """Print the consolidated benchmarking/ranking table for the chosen metric set."""
    cfg = _load(config, metric_set, out)
    from .metric_sets import metric_set as get_set
    df = load_percase(cfg)
    table = consolidated_ranking(df, get_set(cfg.metric_set))
    typer.echo(table.to_string())


if __name__ == "__main__":
    app()
