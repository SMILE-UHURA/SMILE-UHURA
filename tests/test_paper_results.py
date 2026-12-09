"""Checks that the pipeline reproduces the numbers reported in the SMILE-UHURA manuscript.

The statistical tests run on the published per-case metrics in paper_results/ and need
no image data. The full reproduction test recomputes every metric from the NIfTI
files; it runs only when SMILE_UHURA_DATA points at the challenge data (see
configs/reproduce_paper.yaml for the expected layout).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from smile_uhura.config import load_config
from smile_uhura.metric_sets import metric_set
from smile_uhura.stats import (complementarity_vs_primary, discriminative_power,
                               expert_correlation, pivot, redundancy, summarise_ratings,
                               wilcoxon_vs_baseline)

ROOT = Path(__file__).resolve().parents[1]
PERCASE = ROOT / "paper_results" / "metrics_percase.csv"
RATINGS = ROOT / "paper_results" / "expert_ratings_per_volume.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(PERCASE)


def test_published_table_shape(df):
    assert len(df) == 198
    assert df["Method"].nunique() == 18
    assert len(df[["Dataset", "Case"]].drop_duplicates()) == 11


def test_kendall_w_and_significant_pairs(df):
    # Figure "Discriminative power of each metric" in the manuscript
    expected = {
        "clRecall_r_le1": (0.791, 96), "clDice": (0.735, 85), "PredCC_spurious_frac": (0.723, 82),
        "clRecall": (0.688, 73), "NSD_1vox": (0.688, 73), "Jaccard": (0.683, 76),
        "Dice": (0.683, 76), "clPrecision": (0.669, 72), "BettiErr1": (0.659, 71),
        "bAVD": (0.651, 66), "MI": (0.594, 59), "BranchRecall_50": (0.380, 23),
        "VolSim": (0.361, 20),
    }
    summary, _ = discriminative_power(df, metric_set("paper"))
    summary = summary.set_index("metric")
    for metric, (w, n_sig) in expected.items():
        assert abs(summary.loc[metric, "kendall_W"] - w) < 1e-3, metric
        assert summary.loc[metric, "n_significant_pairs"] == n_sig, metric


def test_ranking_agreement_with_dice(df):
    metrics = metric_set("paper")
    _, results = discriminative_power(df, metrics)
    within = redundancy(results)
    comp = complementarity_vs_primary(results, "Dice", within).set_index("metric")
    tau = comp["kendall_tau_vs_Dice"]
    assert round(tau["MI"], 3) == 0.603
    assert round(tau["clDice"], 3) == 0.852
    assert round(tau["bAVD"], 3) == 0.884
    assert round(tau["clRecall_r_le1"], 3) == -0.113
    assert round(comp.loc["clRecall_r_le1", "tau_boot_lo"], 3) == -0.302
    assert round(comp.loc["clRecall_r_le1", "tau_boot_hi"], 3) == -0.052
    rho = within["Dice"]
    assert round(rho["clRecall"], 3) == -0.144
    assert round(rho["clRecall_r_le1"], 3) == -0.221
    assert round(rho["BranchRecall_50"], 3) == -0.026
    assert round(rho["NSD_1vox"], 3) == 0.970


def _expert_table(df, volumes):
    ratings = summarise_ratings(pd.read_csv(RATINGS), volumes, gate={"Q1": "Q2"})
    e = expert_correlation(df, ratings, metric_set("consolidated"))
    return (e.pivot_table(index="metric", columns=["dataset", "criterion"], values="rho").round(3),
            e.pivot_table(index="metric", columns=["dataset", "criterion"], values="p_holm").round(3))


def test_expert_correlation_reference_volumes(df):
    # Table A.21: the 11 rated volumes that have a reference segmentation
    rho, p = _expert_table(df, set(zip(df["Dataset"], df["Case"])))
    assert list(rho.loc["Dice"]) == [0.086, 0.581, 0.594, 0.825]
    assert list(rho.loc["bAVD"]) == [0.085, 0.596, 0.768, 0.902]
    assert list(rho.loc["clDice"]) == [0.211, 0.633, 0.774, 0.951]
    assert list(rho.loc["clPrecision"]) == [-0.003, 0.537, 0.824, 0.891]
    assert list(rho.loc["clRecall_r_le1"]) == [0.559, 0.069, -0.059, -0.203]
    assert list(rho.loc["BranchRecall_50"]) == [0.587, 0.278, -0.301, -0.122]
    assert list(rho.loc["BettiErr1"]) == [0.227, 0.744, 0.790, 0.964]
    assert p.loc["BranchRecall_50", ("Open", "Q1")] == 0.073


def test_expert_correlation_all_rated_volumes(df):
    # Table A.22: all 17 fully rated volumes (6 Open, 11 Secret)
    rho, p = _expert_table(df, None)
    assert list(rho.loc["Dice"]) == [0.138, 0.563, 0.625, 0.766]
    assert list(rho.loc["bAVD"]) == [0.118, 0.561, 0.706, 0.915]
    assert list(rho.loc["clDice"]) == [0.242, 0.608, 0.807, 0.912]
    assert list(rho.loc["clPrecision"]) == [0.084, 0.488, 0.741, 0.970]
    assert list(rho.loc["clRecall_r_le1"]) == [0.547, 0.088, -0.027, -0.302]
    assert list(rho.loc["BranchRecall_50"]) == [0.618, 0.285, -0.272, -0.156]
    assert list(rho.loc["BettiErr1"]) == [0.259, 0.733, 0.775, 0.948]
    assert p.loc["BranchRecall_50", ("Open", "Q1")] == 0.044


def test_reference_sensitivity_tables(tmp_path):
    # Appendix E tables, from the published per-case sensitivity results
    import subprocess
    import sys

    script = ROOT / "scripts" / "reference_sensitivity" / "analyse.py"
    subprocess.run([sys.executable, str(script), "--out", str(tmp_path)], check=True,
                   capture_output=True)
    main = (tmp_path / "tab_sens_main.tex").read_text(encoding="utf-8").splitlines()
    assert main[0] == r"  Consensus-augmented ($\geq 9$/18) & 1.23 & 0.80 & 5 & 0.67 & 8 \\"
    assert main[2] == r"  Dilated by one voxel & 1.99 & 0.56 & 9 & 0.28 & 12 \\"
    assert main[3] == r"  Morphologically opened & 0.75 & 0.78 & 7 & 0.79 & 4 \\"


def test_cases_sharing_an_id_across_datasets_stay_separate():
    df = pd.DataFrame({
        "Dataset": ["A", "A", "B", "B"], "Case": ["c1", "c1", "c1", "c1"],
        "Method": ["m1", "m2", "m1", "m2"], "Dice": [0.1, 0.2, 0.3, 0.4],
    })
    mat = pivot(df, "Dice")
    assert mat.shape == (2, 2)
    assert mat.loc[("B", "c1"), "m2"] == 0.4


def test_wilcoxon_uses_configured_alpha():
    rows = []
    for i in range(8):
        rows += [{"Dataset": "A", "Case": f"c{i}", "Method": "base", "Dice": 0.5 + 0.01 * i},
                 {"Dataset": "A", "Case": f"c{i}", "Method": "new", "Dice": 0.6 + 0.01 * i}]
    df = pd.DataFrame(rows)
    metrics = {"Dice": ("Dice", True, "overlap")}
    p = wilcoxon_vs_baseline(df, "base", metrics).loc[0, "p_holm"]   # 2 / 2**8
    assert wilcoxon_vs_baseline(df, "base", metrics, alpha=0.05).loc[0, "significant"]
    assert not wilcoxon_vs_baseline(df, "base", metrics, alpha=p / 2).loc[0, "significant"]


@pytest.mark.skipif(not os.environ.get("SMILE_UHURA_DATA"),
                    reason="set SMILE_UHURA_DATA to the challenge data to run the full reproduction")
def test_full_reproduction(tmp_path):
    from smile_uhura.runner import run_metrics

    cfg = load_config(ROOT / "configs" / "reproduce_paper.yaml")
    cfg.out_dir = tmp_path
    out = pd.read_csv(run_metrics(cfg, verbose=False))
    assert (tmp_path / "skipped.json").read_text(encoding="utf-8").strip() == "[]"
    published = pd.read_csv(PERCASE)
    merged = out.merge(published, on=["Dataset", "Case", "Method"], suffixes=("", "_pub"),
                       validate="one_to_one")
    assert len(merged) == 198
    for col in ["Dice", "Jaccard", "VolSim", "MI", "bAVD", "clDice", "clPrecision",
                "clRecall_r_le1", "BranchRecall_50", "BettiErr1"]:
        assert (merged[col] - merged[f"{col}_pub"]).abs().max() < 1e-9, col


def test_latex_and_file_names_are_escaped():
    from smile_uhura.config import safe_name
    from smile_uhura.tables import tex

    assert tex("ADAR_LAB 50% & more") == r"ADAR\_LAB 50\% \& more"
    assert safe_name("../evil name") == "evil_name"
