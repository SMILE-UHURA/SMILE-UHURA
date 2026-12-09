"""Resolve cases and methods for a dataset from its config, no folder-layout assumptions
beyond: one NIfTI per case in gt_dir, one sub-folder per method in pred_root.
"""

from __future__ import annotations

from pathlib import Path

from .config import DatasetConfig


def list_cases(gt_dir: Path) -> list[str]:
    """Case IDs are NIfTI file stems (handling both .nii and .nii.gz)."""
    names = set()
    for p in sorted(gt_dir.iterdir()):
        if p.name.endswith(".nii.gz"):
            names.add(p.name[: -len(".nii.gz")])
        elif p.name.endswith(".nii"):
            names.add(p.name[: -len(".nii")])
    return sorted(names)


def find_gt_file(gt_dir: Path, case: str) -> Path:
    for suffix in (".nii.gz", ".nii"):
        p = gt_dir / f"{case}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no ground-truth file for case {case!r} in {gt_dir}")


def resolve_methods(cfg: DatasetConfig) -> dict[str, str]:
    """Map each method sub-folder under pred_root to its display name.

    If `method_map` is given, only listed folders are used (missing folders raise).
    Otherwise every sub-folder of pred_root is used, named after itself.
    Folders whose *display* names collide (optionally case-insensitively) are merged,
    so e.g. `LSGroup`/`LSgroup` both score into one method.
    """
    folders = sorted(p.name for p in cfg.pred_root.iterdir() if p.is_dir())
    if cfg.method_map:
        missing = [f for f in cfg.method_map if f not in folders]
        if missing:
            raise FileNotFoundError(
                f"method_map folders not found under {cfg.pred_root}: {missing}")
        mapping = {f: cfg.method_map[f] for f in cfg.method_map if f in folders}
    else:
        mapping = {f: f for f in folders}

    if cfg.case_insensitive_aliasing:
        canon: dict[str, str] = {}
        for folder, display in list(mapping.items()):
            key = display.lower()
            canon.setdefault(key, display)
            mapping[folder] = canon[key]

    return mapping
