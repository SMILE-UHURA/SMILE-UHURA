"""Resumable per-case-method metric computation -> percase CSV."""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path

from .config import PipelineConfig
from .discovery import find_gt_file, list_cases, resolve_methods
from .io import find_case_file, read_mask
from .metrics.core import Reference, score

PERCASE_CSV_NAME = "metrics_percase.csv"
SKIPPED_JSON_NAME = "skipped.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_metrics(cfg: PipelineConfig, verbose: bool = True) -> Path:
    """Compute every metric for every case-method pair, writing a resumable CSV.

    Existing rows in `out_dir/metrics_percase.csv` are skipped, so re-running after
    an interruption (or after adding a new method/case) only computes new rows.
    """
    log = _log if verbose else (lambda msg: None)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = cfg.out_dir / PERCASE_CSV_NAME

    done: set[tuple[str, str, str]] = set()
    fieldnames: list[str] | None = None
    if out_csv.exists():
        with out_csv.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            fieldnames = list(rdr.fieldnames or [])
            for row in rdr:
                done.add((row["Dataset"], row["Case"], row["Method"]))
        log(f"resuming: {len(done)} rows already present")

    skipped: list[dict] = []
    n_new = 0

    for ds in cfg.datasets:
        cases = list_cases(ds.gt_dir)
        method_map = resolve_methods(ds)
        method_dirs = sorted({(folder, display) for folder, display in method_map.items()})
        for case in cases:
            pending = [(f, m) for f, m in method_dirs if (ds.name, case, m) not in done]
            if not pending:
                log(f"{ds.name}/{case}: already complete")
                continue
            gt_path = find_gt_file(ds.gt_dir, case)
            log(f"{ds.name}/{case}: loading reference {gt_path.name}")
            gt, _meta = read_mask(gt_path)
            ref = Reference(gt, log=log)
            for folder, method in pending:
                pred_path = find_case_file(ds.pred_root / folder, case)
                if pred_path is None:
                    skipped.append({"Dataset": ds.name, "Case": case, "Method": method,
                                     "Reason": "no prediction file"})
                    log(f"      {method}: MISSING")
                    continue
                pred, pmeta = read_mask(pred_path)
                if tuple(pmeta["shape"]) != tuple(ref.shape):
                    skipped.append({"Dataset": ds.name, "Case": case, "Method": method,
                                     "Reason": f"shape {pmeta['shape']} vs {ref.shape}"})
                    log(f"      {method}: SHAPE MISMATCH")
                    del pred
                    continue
                t0 = time.time()
                values = score(ref, pred)
                del pred
                gc.collect()
                row = {"Dataset": ds.name, "Case": case, "Method": method, **values}
                if fieldnames is None:
                    fieldnames = list(row)
                write_header = not out_csv.exists()
                with out_csv.open("a", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
                    if write_header:
                        w.writeheader()
                    w.writerow(row)
                n_new += 1
                log(f"      {method}: Dice={values['Dice']:.4f} clDice={values['clDice']:.4f} "
                    f"({time.time() - t0:.1f}s)")
            del ref, gt
            gc.collect()

    (cfg.out_dir / SKIPPED_JSON_NAME).write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    log(f"done. new rows={n_new} skipped={len(skipped)}")
    return out_csv
