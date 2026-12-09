"""Synthetic sanity checks for the combined metric engine (no external data needed)."""

from __future__ import annotations

import numpy as np

from smile_uhura.metrics import core as M


def test_betti_solid_cube():
    solid = np.zeros((20, 20, 20), bool)
    solid[5:15, 5:15, 5:15] = True
    assert M.betti_patch(solid) == (1, 0)


def test_betti_two_cubes():
    two = np.zeros((20, 20, 20), bool)
    two[2:6, 2:6, 2:6] = True
    two[12:16, 12:16, 12:16] = True
    assert M.betti_patch(two) == (2, 0)


def test_betti_solid_torus():
    zz, yy, xx = np.mgrid[0:32, 0:32, 0:32]
    R, r = 9.0, 3.0
    torus = (np.sqrt((np.sqrt((yy - 16.0) ** 2 + (xx - 16.0) ** 2) - R) ** 2
                      + (zz - 16.0) ** 2) <= r)
    assert M.betti_patch(torus) == (1, 1)


def _y_tree():
    vol = np.zeros((60, 60, 60), bool)
    vol[28:32, 28:32, 10:50] = True   # trunk along x
    vol[28:32, 20:24, 30:50] = True   # branch 1
    vol[28:32, 36:40, 30:50] = True   # branch 2
    vol[28:32, 20:40, 30:34] = True   # connector
    return vol


def test_perfect_prediction():
    vol = _y_tree()
    ref = M.Reference(vol.copy())
    perfect = M.score(ref, vol.copy())
    assert abs(perfect["Dice"] - 1) < 1e-12
    assert abs(perfect["Jaccard"] - 1) < 1e-12
    assert abs(perfect["VolSim"] - 1) < 1e-12
    assert abs(perfect["clDice"] - 1) < 1e-12
    assert abs(perfect["BranchRecall_50"] - 1) < 1e-12
    assert abs(perfect["NSD_1vox"] - 1) < 1e-12
    assert perfect["ASSD"] == 0
    assert perfect["bAVD"] == 0
    assert perfect["beta0_err"] == 0
    assert perfect["BettiErr0"] == 0 and perfect["BettiErr1"] == 0
    assert perfect["GTCC_detected_frac"] == 1
    assert perfect["PredCC_spurious_frac"] == 0


def test_broken_branch_hurts_cldice_more_than_dice():
    vol = _y_tree()
    ref = M.Reference(vol.copy())
    broken = vol.copy()
    broken[:, 20:24, 38:42] = False
    b = M.score(ref, broken)
    assert (1 - b["clDice"]) > (1 - b["Dice"])
    assert b["beta0_pred"] > 1


def test_spurious_blob_flags_spurious_component_and_skeleton_defect():
    vol = _y_tree()
    ref = M.Reference(vol.copy())
    blob = vol.copy()
    blob[5:9, 5:9, 5:9] = True
    s = M.score(ref, blob)
    assert s["PredCC_spurious_frac"] > 0
    # scikit-image's 3D thinning annihilates a solid 4x4x4 blob, so the standard
    # clPrecision (matching the reference clDice implementation) is blind to it --
    # documented library behaviour, asserted here so a scikit-image change is caught.
    assert s["clPrecision"] == 1
    assert s["clPrecision_cc"] < 1
    assert abs(s["clRecall"] - 1) < 1e-12
