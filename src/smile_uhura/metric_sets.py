"""Definitions of the reportable metric sets.

Each entry maps a raw column name (as produced by `smile_uhura.metrics.core.score`)
to a (display label, higher_is_better, family) tuple. `metric_set()` returns the
ordered dict for one of the named sets in `SETS`.
"""

from __future__ import annotations

# column -> (label, higher_is_better, family)
ALL_METRICS: dict[str, tuple[str, bool, str]] = {
    "Dice": ("Dice", True, "overlap"),
    "Jaccard": ("Jaccard", True, "overlap"),
    "VolSim": ("VolSim", True, "overlap"),
    "MI": ("MI", True, "information"),
    "bAVD": ("bAVD", False, "boundary"),
    "clDice": ("clDice", True, "centreline"),
    "clPrecision": ("clPrecision (Tprec)", True, "centreline"),
    "clRecall": ("clRecall (Tsens)", True, "centreline"),
    "clRecall_r_le1": (r"clRecall, r<=1 vox", True, "calibre"),
    "clRecall_r_1to2": (r"clRecall, 1<r<=2 vox", True, "calibre"),
    "clRecall_r_2to3": (r"clRecall, 2<r<=3 vox", True, "calibre"),
    "clRecall_r_gt3": (r"clRecall, r>3 vox", True, "calibre"),
    "BranchRecall_50": ("Branch detection @50%", True, "branch"),
    "BranchRecall_80": ("Branch detection @80%", True, "branch"),
    "BranchRecall_50_r_le1": (r"Branch detection @50%, r<=1 vox", True, "branch"),
    "BranchCoverage_mean": ("Mean branch coverage", True, "branch"),
    "beta0_err": (r"|d beta0| (global)", False, "topology"),
    "BettiErr0": ("Betti-0 error (patch)", False, "topology"),
    "BettiErr1": ("Betti-1 error (patch)", False, "topology"),
    "LargestCCFraction": ("Largest-CC fraction", True, "topology"),
    "GTCC_detected_frac": ("Reference components detected", True, "topology"),
    "PredCC_spurious_frac": ("Spurious predicted components", False, "topology"),
    "NSD_1vox": ("NSD (tau = 1 vox)", True, "boundary"),
    "NSD_2vox": ("NSD (tau = 2 vox)", True, "boundary"),
    "ASSD": ("ASSD (vox)", False, "boundary"),
    "HD95": ("HD95 (vox)", False, "boundary"),
    "clDice_cc": ("clDice (component-preserving)", True, "sensitivity"),
    "clPrecision_cc": ("clPrecision (component-preserving)", True, "sensitivity"),
}

# The five metrics declared in the ISBI 2023 challenge protocol.
CHALLENGE = ["Dice", "Jaccard", "VolSim", "MI", "bAVD"]

# All vessel-specific measures computed post-hoc (excludes the challenge five).
VESSEL = [
    "clDice", "clPrecision", "clRecall",
    "clRecall_r_le1", "clRecall_r_1to2", "clRecall_r_2to3", "clRecall_r_gt3",
    "BranchRecall_50", "BranchRecall_80", "BranchRecall_50_r_le1", "BranchCoverage_mean",
    "beta0_err", "BettiErr0", "BettiErr1",
    "LargestCCFraction", "GTCC_detected_frac", "PredCC_spurious_frac",
    "NSD_1vox", "NSD_2vox", "ASSD", "HD95",
]

# The recommended reporting set (default): one metric per evaluation axis.
CONSOLIDATED = [
    "Dice", "bAVD", "clDice", "clPrecision", "clRecall_r_le1", "BranchRecall_50", "BettiErr1",
]

# The thirteen metrics compared against each other in the manuscript (Kendall's W
# figure, redundancy heatmap): the challenge five plus the vessel-specific measures
# that were carried forward.
PAPER = CHALLENGE + [
    "clDice", "clPrecision", "clRecall", "clRecall_r_le1", "BranchRecall_50",
    "BettiErr1", "PredCC_spurious_frac", "NSD_1vox",
]

SETS: dict[str, list[str]] = {
    "challenge": CHALLENGE,
    "vessel": VESSEL,
    "consolidated": CONSOLIDATED,
    "paper": PAPER,
    "all": CHALLENGE + VESSEL,
}


def metric_set(name: str) -> dict[str, tuple[str, bool, str]]:
    """Return {column: (label, higher_is_better, family)} for a named set."""
    try:
        cols = SETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown metric set {name!r}; choose one of {list(SETS)}") from exc
    return {c: ALL_METRICS[c] for c in cols}
