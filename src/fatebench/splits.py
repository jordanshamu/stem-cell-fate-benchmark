"""Clone-level splits.

Sister cells from one clone share both their fate and much of their expression, so a
cell-level random split puts near-copies of test cells into training. Here the unit of
splitting is the clone: every cell of a clone lands in the same split. The bucket comes
from a hash of the clone index, so the split depends on nothing but the clone ID and a
fixed salt, and anyone can recompute it.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np


def clone_bucket(clone_idx: int, salt: str) -> int:
    digest = hashlib.sha256(f"{salt}:{int(clone_idx)}".encode()).hexdigest()
    return int(digest[:8], 16) % 100


def assign_clone_splits(
    n_clones: int, salt: str, train_buckets: int, val_buckets: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (bucket, split) arrays indexed by clone."""
    buckets = np.array([clone_bucket(i, salt) for i in range(n_clones)], dtype=np.int64)
    split = np.where(
        buckets < train_buckets,
        "train",
        np.where(buckets < train_buckets + val_buckets, "val", "test"),
    )
    return buckets, split


def cell_splits(clone_of_cell: np.ndarray, clone_split: np.ndarray) -> np.ndarray:
    """Split of each cell: its clone's split, 'none' without a barcode, 'multi' if
    the cell carries barcodes from more than one clone."""
    out = np.full(clone_of_cell.shape, "none", dtype=object)
    has = clone_of_cell >= 0
    out[has] = clone_split[clone_of_cell[has]]
    out[clone_of_cell == -2] = "multi"
    return out.astype(str)


def reference_mask(cell_split: np.ndarray) -> np.ndarray:
    """Cells allowed in unsupervised steps (gene selection, scaling, PCA, pretraining):
    training clones and cells without a barcode. No cell from a validation or test
    clone is ever used, labeled or not."""
    return np.isin(cell_split, ["train", "none"])


def split_manifest(clone_split: np.ndarray, buckets: np.ndarray, salt: str) -> dict:
    out = {"salt": salt, "n_clones": int(clone_split.size), "splits": {}}
    for name in ("train", "val", "test"):
        ids = np.flatnonzero(clone_split == name).tolist()
        out["splits"][name] = {
            "n_clones": len(ids),
            "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        }
    out["bucket_counts"] = np.bincount(buckets, minlength=100).tolist()
    return out
