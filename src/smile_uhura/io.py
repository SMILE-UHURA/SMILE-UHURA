"""NIfTI loading, binarised to the foreground convention used throughout: voxel > 0."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def read_mask(path: Path) -> tuple[np.ndarray, dict]:
    """Load a NIfTI file and binarise it (foreground = voxel value > 0).

    Returns the boolean mask and a small metadata dict (shape, voxel spacing in mm).
    """
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    zooms = img.header.get_zooms()[:3]
    return data > 0, {
        "shape": tuple(int(d) for d in data.shape[:3]),
        "spacing_mm": [float(abs(z)) for z in zooms],
    }


def find_case_file(method_dir: Path, case: str) -> Path | None:
    """Locate a prediction file for `case` inside `method_dir` (any NIfTI extension)."""
    direct = method_dir / f"{case}.nii.gz"
    if direct.exists():
        return direct
    direct = method_dir / f"{case}.nii"
    if direct.exists():
        return direct
    hits = sorted(method_dir.rglob(f"{case}.nii*"))
    return hits[0] if hits else None
