"""Combined metric engine: challenge metrics + vessel-specific metrics in one pass.

Computing both families together lets per-case work (connected-component labelling,
skeletonisation, surface distance trees) be shared instead of duplicated, and
guarantees the two families are always evaluated on identical binarised masks.

Challenge metrics (5, declared in the SMILE-UHURA protocol, EvaluateSegmentation-
compatible): Dice, Jaccard, VolSim, MI, bAVD.

Vessel-specific metrics (post-hoc, Metrics Reloaded-aligned): clDice and its two
components (clPrecision/clRecall), calibre-stratified centreline recall, branch-level
detection, patch-wise Betti errors, component-level connectivity, boundary metrics
(NSD/ASSD/HD95). Definitions follow the SMILE-UHURA paper; see the README for a summary.

All lengths/radii are reported in voxels; the caller is responsible for knowing the
voxel spacing of their own data if physical units are required.
"""

from __future__ import annotations

import gc
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from skimage.measure import euler_number

CALIBRE_EDGES = [0.0, 1.0, 2.0, 3.0, np.inf]
CALIBRE_NAMES = ["r_le1", "r_1to2", "r_2to3", "r_gt3"]

PATCH = 64
MIN_BRANCH_LEN = 5
COVERAGE_THRESHOLDS = (0.5, 0.8)
NSD_TOL = (1.0, 2.0)

CONN26 = np.ones((3, 3, 3), dtype=bool)
CONN6 = ndimage.generate_binary_structure(3, 1)

OFFSETS = [(dz, dy, dx)
           for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
           if (dz, dy, dx) != (0, 0, 0)]


# --------------------------------------------------------------------------- #
# skeletonisation
# --------------------------------------------------------------------------- #

def robust_skeletonize(mask, lab, n_cc, fg_idx, fg_lab):
    """Skeletonise, then restore one voxel per annihilated connected component.

    scikit-image's 3D thinning (Lee) deletes some connected components in their
    entirety (any solid cube of even side length collapses to an empty skeleton),
    which violates the defining property of a skeleton (homotopy equivalence with
    the object) and silently flatters clPrecision for methods that produce speckle
    noise. One representative voxel is reinstated per annihilated component to
    restore beta0 of the skeleton, leaving correctly thinned components untouched.
    """
    sk = np.ascontiguousarray(skeletonize(mask))
    if n_cc == 0:
        return sk, np.empty(0, dtype=np.int64)
    present = np.unique(lab.ravel()[np.flatnonzero(sk.ravel())])
    present = present[present > 0]
    keep = np.ones(n_cc + 1, dtype=bool)
    keep[0] = False
    keep[present] = False
    missing = np.flatnonzero(keep)
    if not missing.size:
        return sk, np.empty(0, dtype=np.int64)
    uniq, first = np.unique(fg_lab, return_index=True)
    add_idx = fg_idx[first[np.isin(uniq, missing)]]
    sk.ravel()[add_idx] = True
    return sk, add_idx


# --------------------------------------------------------------------------- #
# skeleton graph / branch decomposition
# --------------------------------------------------------------------------- #

def branch_decomposition(coords: np.ndarray, shape, radii: np.ndarray) -> list[dict]:
    """Split a binary skeleton (given by its voxel coordinates) into branches."""
    if coords.size == 0:
        return []
    lut = {(int(z), int(y), int(x)): i for i, (z, y, x) in enumerate(coords)}
    neighbours: list[list[int]] = [[] for _ in range(len(coords))]
    for i, (z, y, x) in enumerate(coords):
        z, y, x = int(z), int(y), int(x)
        for dz, dy, dx in OFFSETS:
            j = lut.get((z + dz, y + dy, x + dx))
            if j is not None and j > i:
                neighbours[i].append(j)
                neighbours[j].append(i)

    degree = np.array([len(n) for n in neighbours], dtype=np.int32)
    flat = np.ravel_multi_index((coords[:, 0], coords[:, 1], coords[:, 2]), shape)

    visited_edge: set[tuple[int, int]] = set()
    branches: list[list[int]] = []

    for kn in np.flatnonzero(degree != 2):
        kn = int(kn)
        for nb in neighbours[kn]:
            if (kn, nb) in visited_edge:
                continue
            path = [kn, nb]
            visited_edge.add((kn, nb))
            visited_edge.add((nb, kn))
            prev, cur = kn, nb
            while degree[cur] == 2:
                nxt = neighbours[cur][0] if neighbours[cur][0] != prev else neighbours[cur][1]
                if (cur, nxt) in visited_edge:
                    break
                visited_edge.add((cur, nxt))
                visited_edge.add((nxt, cur))
                path.append(nxt)
                prev, cur = cur, nxt
            branches.append(path)

    # closed loops made entirely of degree-2 voxels
    seen: set[int] = set()
    for i in range(len(coords)):
        if degree[i] != 2 or i in seen:
            continue
        comp = [i]
        seen.add(i)
        stack = [i]
        is_loop = True
        while stack:
            cur = stack.pop()
            if degree[cur] != 2:
                is_loop = False
            for nb in neighbours[cur]:
                if nb not in seen:
                    seen.add(nb)
                    comp.append(nb)
                    stack.append(nb)
        if is_loop and len(comp) > 2:
            if any((a, b) not in visited_edge for a in comp for b in neighbours[a]):
                branches.append(comp)

    out = []
    for path in branches:
        idx = np.asarray(path, dtype=np.int64)
        deg_ends = degree[idx[[0, -1]]]
        out.append({
            "flat": flat[idx],
            "length": int(len(idx)),
            "radius": float(np.median(radii[idx])),
            "is_spur": bool((deg_ends == 1).any()),
        })
    return out


# --------------------------------------------------------------------------- #
# topology helpers
# --------------------------------------------------------------------------- #

def betti_patch(patch: np.ndarray) -> tuple[int, int]:
    """(beta0, beta1) of a binary patch: 26-connected foreground, 6-connected bg."""
    if not patch.any():
        return 0, 0
    b0 = ndimage.label(patch, structure=CONN26)[1]
    chi = int(euler_number(patch, connectivity=3))
    lab, n = ndimage.label(~patch, structure=CONN6)
    if n == 0:
        b2 = 0
    else:
        border = set()
        for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
            border.update(np.unique(face).tolist())
        border.discard(0)
        b2 = n - len(border)
    return int(b0), int(b0 + b2 - chi)


def patch_slices(shape) -> list[tuple[slice, slice, slice]]:
    return [(slice(z0, min(z0 + PATCH, shape[0])),
             slice(y0, min(y0 + PATCH, shape[1])),
             slice(x0, min(x0 + PATCH, shape[2])))
            for z0 in range(0, shape[0], PATCH)
            for y0 in range(0, shape[1], PATCH)
            for x0 in range(0, shape[2], PATCH)]


def surface(mask: np.ndarray) -> np.ndarray:
    """6-connected inner boundary (as in EvaluateSegmentation)."""
    return mask & ~ndimage.binary_erosion(mask, structure=CONN6, border_value=0)


def mutual_information_bits(tp: int, fp: int, fn: int, tn: int) -> float:
    """Binary MI in bits, matching EvaluateSegmentation's MUTINF implementation."""
    n = float(tp + fp + fn + tn)
    if n == 0:
        return float("nan")

    def entropy(counts: tuple[int, ...]) -> float:
        return -sum((c / n) * math.log2(c / n) for c in counts if c)

    return entropy((tn + fn, fp + tp)) + entropy((tn + fp, fn + tp)) - entropy((tn, fn, fp, tp))


# --------------------------------------------------------------------------- #
# reference-side pre-computation (once per case, reused by every method)
# --------------------------------------------------------------------------- #

class Reference:
    """Precomputed reference-mask quantities, shared across all methods scored on it."""

    def __init__(self, gt: np.ndarray, log=lambda msg: None):
        self.gt = gt
        self.shape = gt.shape
        self.n_gt = int(gt.sum())

        log("    reference connected components")
        lab, self.beta0 = ndimage.label(gt, structure=CONN26)
        self.gt_flat = np.flatnonzero(gt.ravel())
        self.gt_cc = lab.ravel()[self.gt_flat].astype(np.int32)

        log("    skeletonising reference")
        skel = np.ascontiguousarray(skeletonize(gt))
        present = np.unique(lab.ravel()[np.flatnonzero(skel.ravel())])
        self.n_cc_no_skeleton = int(self.beta0 - (present > 0).sum())
        del lab, present
        gc.collect()
        self.n_skel = int(skel.sum())
        skel_coords = np.argwhere(skel)

        log("    radius map at the centreline")
        dist = ndimage.distance_transform_edt(gt)
        skel_radii = dist[skel].astype(np.float32)
        del dist, skel
        gc.collect()

        self.skel_flat = np.ravel_multi_index(
            (skel_coords[:, 0], skel_coords[:, 1], skel_coords[:, 2]), self.shape)
        self.skel_radii = skel_radii
        self.skel_bin = np.clip(
            np.digitize(skel_radii, CALIBRE_EDGES[1:-1], right=True),
            0, len(CALIBRE_NAMES) - 1).astype(np.uint8)

        log("    branch decomposition")
        branches = branch_decomposition(skel_coords, self.shape, skel_radii)
        del skel_coords
        self.branches = [b for b in branches
                          if not (b["is_spur"] and b["length"] < MIN_BRANCH_LEN)]
        self.branch_flat = [b["flat"] for b in self.branches]
        self.branch_radius = np.array([b["radius"] for b in self.branches], dtype=np.float64)
        del branches
        gc.collect()

        log("    reference surface")
        gs = surface(gt)
        self.gt_surface_coords = np.argwhere(gs)
        del gs
        gc.collect()
        self.gt_surface_tree = cKDTree(self.gt_surface_coords)

        log("    reference patch Betti numbers")
        self.patches = [s for s in patch_slices(self.shape) if gt[s].any()]
        self.patch_betti = [betti_patch(gt[s]) for s in self.patches]

        log(f"    gt voxels={self.n_gt} centreline={self.n_skel} "
            f"branches={len(self.branches)} beta0={self.beta0} surface={len(self.gt_surface_coords)} "
            f"patches={len(self.patches)}")


# --------------------------------------------------------------------------- #
# per-method scoring
# --------------------------------------------------------------------------- #

def score(ref: Reference, pred: np.ndarray) -> dict:
    """Score one prediction against a precomputed `Reference`, all metrics at once."""
    gt = ref.gt
    res: dict = {}
    pred_flat = pred.ravel()

    n_pred = int(pred.sum())
    tp = int(np.count_nonzero(pred_flat[ref.gt_flat]))
    fp = n_pred - tp
    fn = ref.n_gt - tp
    tn = int(gt.size - tp - fp - fn)
    res.update(TP=tp, FP=fp, FN=fn, TN=tn)
    dice_den = 2 * tp + fp + fn
    jac_den = tp + fp + fn
    res["Dice"] = 2 * tp / dice_den if dice_den else float("nan")
    res["Jaccard"] = tp / jac_den if jac_den else float("nan")
    res["Recall"] = tp / ref.n_gt if ref.n_gt else float("nan")
    res["Precision"] = tp / n_pred if n_pred else float("nan")
    res["VolSim"] = 1 - abs(fn - fp) / dice_den if dice_den else float("nan")
    res["MI"] = mutual_information_bits(tp, fp, fn, tn)

    # ---- connectivity / topology (labels also feed the skeleton guard) ----- #
    lab, n_cc = ndimage.label(pred, structure=CONN26)
    pred_fg = np.flatnonzero(pred_flat)
    pred_lab = lab.ravel()[pred_fg]
    res["beta0_pred"] = int(n_cc)
    res["beta0_gt"] = ref.beta0
    res["beta0_err"] = abs(int(n_cc) - ref.beta0)
    if n_cc:
        sizes = np.bincount(pred_lab, minlength=n_cc + 1)
        sizes[0] = 0
        res["LargestCCFraction"] = float(sizes.max() / sizes.sum())
        lab_at_gt = lab.ravel()[ref.gt_flat]
        overlapping = np.unique(lab_at_gt[lab_at_gt > 0])
        res["PredCC_spurious_frac"] = float(1.0 - overlapping.size / n_cc)
        hit_gt = pred_flat[ref.gt_flat]
        detected = np.unique(ref.gt_cc[hit_gt])
        res["GTCC_detected_frac"] = float(detected.size / ref.beta0) if ref.beta0 else float("nan")
        del lab_at_gt, hit_gt, sizes, overlapping, detected
    else:
        res["LargestCCFraction"] = float("nan")
        res["PredCC_spurious_frac"] = float("nan")
        res["GTCC_detected_frac"] = 0.0

    # ---- clDice ------------------------------------------------------------ #
    skel_pred, add_idx = robust_skeletonize(pred, lab, n_cc, pred_fg, pred_lab)
    del lab, pred_lab, pred_fg
    gc.collect()
    n_add = int(add_idx.size)
    n_add_in_gt = int(gt.ravel()[add_idx].sum()) if n_add else 0
    n_sp_cc = int(skel_pred.sum())
    tp_sp_cc = int(np.count_nonzero(skel_pred & gt))
    del skel_pred, add_idx
    gc.collect()
    # standard clDice: the plain scikit-image skeleton, as in the reference
    # implementation of Shit et al. (see robust_skeletonize docstring)
    n_sp = n_sp_cc - n_add
    tp_sp = tp_sp_cc - n_add_in_gt
    tprec = float(tp_sp / n_sp) if n_sp else float("nan")
    tprec_cc = float(tp_sp_cc / n_sp_cc) if n_sp_cc else float("nan")

    hit_skel = pred_flat[ref.skel_flat]
    tsens = float(hit_skel.mean()) if ref.n_skel else float("nan")

    def _harm(a, b):
        return (2 * a * b / (a + b)
                if np.isfinite(a) and np.isfinite(b) and (a + b) > 0 else 0.0)

    res["clPrecision"] = tprec
    res["clRecall"] = tsens
    res["clDice"] = _harm(tprec, tsens)
    res["clPrecision_cc"] = tprec_cc
    res["clDice_cc"] = _harm(tprec_cc, tsens)
    res["pred_centreline_voxels"] = n_sp
    res["gt_centreline_voxels"] = ref.n_skel
    res["centreline_length_ratio"] = n_sp / ref.n_skel if ref.n_skel else float("nan")
    res["pred_cc_without_skeleton"] = n_add

    # ---- calibre-stratified centreline recall ------------------------------ #
    for b, name in enumerate(CALIBRE_NAMES):
        ms = ref.skel_bin == b
        res[f"clRecall_{name}"] = float(hit_skel[ms].mean()) if ms.any() else float("nan")
        res[f"n_skel_{name}"] = int(ms.sum())

    # ---- branch-level detection -------------------------------------------- #
    covs = np.array([pred_flat[f].mean() for f in ref.branch_flat], dtype=np.float64)
    rads = ref.branch_radius
    res["n_branches"] = int(covs.size)
    res["BranchCoverage_mean"] = float(covs.mean()) if covs.size else float("nan")
    for thr in COVERAGE_THRESHOLDS:
        res[f"BranchRecall_{int(thr * 100)}"] = (
            float((covs >= thr).mean()) if covs.size else float("nan"))
    for b, name in enumerate(CALIBRE_NAMES):
        lo, hi = CALIBRE_EDGES[b], CALIBRE_EDGES[b + 1]
        m = (rads > lo) & (rads <= hi) if b else (rads <= hi)
        res[f"BranchRecall_50_{name}"] = float((covs[m] >= 0.5).mean()) if m.any() else float("nan")
        res[f"n_branch_{name}"] = int(m.sum())

    # ---- boundary metrics: NSD/ASSD/HD95/bAVD (shared surface KD-trees) ---- #
    if n_pred:
        ps = surface(pred)
        ps_coords = np.argwhere(ps)
        del ps
        gc.collect()
        pred_surface_tree = cKDTree(ps_coords)
        d_g2p = pred_surface_tree.query(ref.gt_surface_coords, workers=-1)[0]
        d_p2g = ref.gt_surface_tree.query(ps_coords, workers=-1)[0]
        n_g, n_p = d_g2p.size, d_p2g.size
        res["ASSD"] = float((d_g2p.sum() + d_p2g.sum()) / (n_g + n_p))
        res["HD95"] = float(max(np.percentile(d_g2p, 95), np.percentile(d_p2g, 95)))
        for tol in NSD_TOL:
            res[f"NSD_{tol:g}vox"] = float(
                ((d_g2p <= tol).sum() + (d_p2g <= tol).sum()) / (n_g + n_p))
        res["gt_surface_voxels"] = int(n_g)
        res["pred_surface_voxels"] = int(n_p)

        # bAVD (EvaluateSegmentation convention): disagreement voxels to the
        # *other* mask's surface, each directed sum normalised by GT foreground
        # count, then averaged. Reuses the surface KD-trees built above.
        fn_mask = gt & ~pred
        fp_mask = pred & ~gt
        fn_coords = np.argwhere(fn_mask)
        fp_coords = np.argwhere(fp_mask)
        fn_sum = float(pred_surface_tree.query(fn_coords, workers=-1)[0].sum()) if fn_coords.size else 0.0
        fp_sum = float(ref.gt_surface_tree.query(fp_coords, workers=-1)[0].sum()) if fp_coords.size else 0.0
        res["bAVD"] = (fn_sum + fp_sum) / (2.0 * ref.n_gt) if ref.n_gt else float("nan")

        del d_g2p, d_p2g, ps_coords, pred_surface_tree, fn_coords, fp_coords
        gc.collect()
    else:
        res["ASSD"] = float("nan")
        res["HD95"] = float("nan")
        for tol in NSD_TOL:
            res[f"NSD_{tol:g}vox"] = float("nan")
        res["gt_surface_voxels"] = int(len(ref.gt_surface_coords))
        res["pred_surface_voxels"] = 0
        res["bAVD"] = float("inf") if ref.n_gt else float("nan")

    # ---- patch-wise Betti errors ------------------------------------------- #
    d0, d1 = [], []
    for sl, (g0, g1) in zip(ref.patches, ref.patch_betti):
        p0, p1 = betti_patch(pred[sl])
        d0.append(abs(p0 - g0))
        d1.append(abs(p1 - g1))
    res["BettiErr0"] = float(np.mean(d0)) if d0 else float("nan")
    res["BettiErr1"] = float(np.mean(d1)) if d1 else float("nan")
    res["n_patches"] = len(d0)
    return res
