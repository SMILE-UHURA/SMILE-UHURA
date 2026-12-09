"""Reference-perturbation sensitivity analysis: metrics against altered references.

For one case, every method is scored against the original reference and against four
perturbed versions of it:

  original      the manual reference
  consensus50   reference plus every voxel predicted by at least half of the methods
  consensus67   reference plus every voxel predicted by at least two thirds of the methods
  dilated1      reference dilated by one voxel (6-connectivity)
  opened        reference after a morphological opening (6-connectivity)

The ten metrics of the analysis are computed with the same definitions as the main
pipeline (smile_uhura.metrics.core), and written to <out>/<Dataset>_<Case>.csv. Run it
once per case, then summarise with analyse.py. Example:

  python scripts/reference_sensitivity/compute.py --config configs/reproduce_paper.yaml \
      --dataset Open --case sub001 --out outputs/reference_sensitivity
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from smile_uhura.config import load_config
from smile_uhura.discovery import find_gt_file, resolve_methods
from smile_uhura.io import find_case_file, read_mask
from smile_uhura.metrics.core import CONN6, Reference, betti_patch, mutual_information_bits


def conditions(gt, vote, n):
    yield "original", gt
    yield "consensus50", gt | (vote >= int(np.ceil(n / 2)))
    yield "consensus67", gt | (vote >= int(np.ceil(2 * n / 3)))
    yield "dilated1", ndi.binary_dilation(gt, structure=CONN6)
    yield "opened", ndi.binary_opening(gt, structure=CONN6)


def run_case(dataset, case: str) -> pd.DataFrame:
    gt, _ = read_mask(find_gt_file(dataset.gt_dir, case))
    preds = {}
    for folder, method in resolve_methods(dataset).items():
        f = find_case_file(dataset.pred_root / folder, case)
        if f is not None:
            preds[method] = np.packbits(read_mask(f)[0].ravel())   # stored compactly
    shape = gt.shape

    def unpack(b):
        return np.unpackbits(b, count=gt.size).view(bool).reshape(shape)

    vote = np.zeros(shape, np.uint8)
    for b in preds.values():
        vote += unpack(b)
    conds = list(conditions(gt, vote, len(preds)))

    # distances from the prediction, needed only on voxels of some reference version
    union = np.zeros(shape, bool)
    for _, g in conds:
        union |= g
    uidx = -np.ones(gt.size, np.int64)
    uflat = np.flatnonzero(union.ravel())
    uidx[uflat] = np.arange(uflat.size)
    del union

    pside = {}
    for k, b in preds.items():
        p = unpack(b)
        pside[k] = dict(skel=np.flatnonzero(skeletonize(p).ravel()),
                        edt=ndi.distance_transform_edt(~p).ravel()[uflat].astype(np.float64),
                        betti={})
        gc.collect()

    rows = []
    for cname, G in conds:
        t = time.time()
        ref = Reference(G)
        dG = ndi.distance_transform_edt(~G).astype(np.float32)
        Gf = G.ravel()
        for k, b in preds.items():
            p = unpack(b)
            ps = pside[k]
            pf = p.ravel()
            n_pred = int(p.sum())
            tp = int(np.count_nonzero(pf[ref.gt_flat]))
            fp, fn = n_pred - tp, ref.n_gt - tp
            tn = int(G.size - tp - fp - fn)
            r = dict(Dataset=dataset.name, Case=case, Method=k, Condition=cname, n_gt=ref.n_gt)
            r["Dice"] = 2 * tp / (2 * tp + fp + fn)
            r["Jaccard"] = tp / (tp + fp + fn)
            r["VolSim"] = 1 - abs(fn - fp) / (2 * tp + fp + fn)
            r["MI"] = mutual_information_bits(tp, fp, fn, tn)
            r["bAVD"] = float(ps["edt"][uidx[ref.gt_flat]].sum()
                              + dG.ravel()[pf].sum(dtype=np.float64)) / (2 * ref.n_gt)
            n_sp = ps["skel"].size
            tprec = np.count_nonzero(Gf[ps["skel"]]) / n_sp if n_sp else np.nan
            hit = pf[ref.skel_flat]
            tsens = hit.mean()
            r["clPrecision"] = tprec
            r["clDice"] = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) > 0 else 0.0
            small = ref.skel_bin == 0
            r["clRecall_r_le1"] = float(hit[small].mean()) if small.any() else np.nan
            covs = np.array([pf[f].mean() for f in ref.branch_flat])
            r["BranchRecall_50"] = float((covs >= 0.5).mean()) if covs.size else np.nan
            d1 = []
            for sl, (_g0, g1) in zip(ref.patches, ref.patch_betti):
                key = (sl[0].start, sl[1].start, sl[2].start)
                if key not in ps["betti"]:
                    ps["betti"][key] = betti_patch(p[sl])
                d1.append(abs(ps["betti"][key][1] - g1))
            r["BettiErr1"] = float(np.mean(d1))
            rows.append(r)
        print(f"{dataset.name}/{case} {cname}: {time.time() - t:.0f}s, reference voxels {ref.n_gt}",
              flush=True)
        del ref, dG
        gc.collect()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="pipeline YAML naming the datasets")
    ap.add_argument("--dataset", required=True, help="dataset name in the config")
    ap.add_argument("--case", required=True, help="case ID")
    ap.add_argument("--out", required=True, type=Path, help="output folder")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dataset = next(d for d in cfg.datasets if d.name == args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    run_case(dataset, args.case).to_csv(args.out / f"{dataset.name}_{args.case}.csv", index=False)


if __name__ == "__main__":
    main()
