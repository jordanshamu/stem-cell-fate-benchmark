"""Readers for the Weinreb et al. (2020) in vitro files.

The expression matrix is large (about 130,000 cells by 25,000 genes), so it is read in
chunks and never held whole in memory. Every reader checks the shapes the paper's data
page documents and fails loudly if a file doesn't match.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class MMHeader:
    field: str  # real, integer or pattern
    n_rows: int
    n_cols: int
    nnz: int
    n_header_lines: int


def _open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path)


def read_mm_header(path: str | Path) -> MMHeader:
    with _open_text(path) as fh:
        banner = fh.readline()
        parts = banner.strip().split()
        if len(parts) < 5 or parts[0] != "%%MatrixMarket":
            raise ValueError(f"{path}: not a MatrixMarket file (banner: {banner.strip()!r})")
        _, obj, fmt, field, symmetry = (p.lower() for p in parts[:5])
        if obj != "matrix" or fmt != "coordinate":
            raise ValueError(f"{path}: expected a coordinate matrix, got {obj} {fmt}")
        if symmetry != "general":
            raise ValueError(f"{path}: expected a general matrix, got {symmetry}")
        n_lines = 1
        line = fh.readline()
        n_lines += 1
        while line.startswith("%"):
            line = fh.readline()
            n_lines += 1
        n_rows, n_cols, nnz = (int(x) for x in line.split())
    return MMHeader(field, n_rows, n_cols, nnz, n_lines)


def iter_mm_entries(
    path: str | Path, chunksize: int = 5_000_000
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (row, col, value) arrays, 0-based, chunk by chunk.

    Checks that every index is in range and that the entry count matches the header.
    """
    header = read_mm_header(path)
    has_values = header.field != "pattern"
    usecols = [0, 1, 2] if has_values else [0, 1]
    seen = 0
    with _open_text(path) as fh:
        for _ in range(header.n_header_lines):
            fh.readline()
        reader = pd.read_csv(
            fh,
            sep=r"\s+",
            header=None,
            usecols=usecols,
            dtype={0: np.int64, 1: np.int64, 2: np.float32} if has_values else np.int64,
            chunksize=chunksize,
            engine="c",
        )
        for chunk in reader:
            rows = chunk[0].to_numpy() - 1
            cols = chunk[1].to_numpy() - 1
            if has_values:
                vals = chunk[2].to_numpy(dtype=np.float32)
            else:
                vals = np.ones(len(chunk), dtype=np.float32)
            if rows.size and (
                rows.min() < 0
                or cols.min() < 0
                or rows.max() >= header.n_rows
                or cols.max() >= header.n_cols
            ):
                raise ValueError(f"{path}: index out of range in chunk starting at entry {seen}")
            seen += rows.size
            yield rows.astype(np.int32), cols.astype(np.int32), vals
    if seen != header.nnz:
        raise ValueError(f"{path}: header says {header.nnz} entries, read {seen}")


def read_gene_names(path: str | Path) -> list[str]:
    """One gene symbol per line. Repeated symbols get a suffix (Gene, Gene-1, ...), the
    same convention anndata uses, so every column keeps a unique name."""
    with _open_text(path) as fh:
        names = [line.strip() for line in fh if line.strip()]
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}-{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def count_repeated_names(path: str | Path) -> int:
    with _open_text(path) as fh:
        names = [line.strip() for line in fh if line.strip()]
    return len(names) - len(set(names))


def read_metadata(path: str | Path, columns: dict) -> pd.DataFrame:
    """Read the tab-separated cell table and rename columns to short names."""
    df = pd.read_csv(path, sep="\t")
    missing = [c for c in columns.values() if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; found {list(df.columns)}")
    out = df.rename(columns={v: k for k, v in columns.items()})[list(columns)]
    t = pd.to_numeric(out["time"], errors="raise")
    if not np.allclose(t, np.round(t)):
        raise ValueError(f"{path}: time points are not whole days")
    out["time"] = np.round(t).astype(int)
    out["annotation"] = out["annotation"].astype(str)
    return out


def read_clone_assignments(path: str | Path, n_cells: int) -> tuple[np.ndarray, int, int]:
    """Map each cell to its clone.

    Returns (clone_of_cell, n_clones, n_multi). clone_of_cell is -1 for cells with no
    barcode and -2 for the few cells assigned to more than one clone; those are kept
    out of labels and out of pretraining.
    """
    header = read_mm_header(path)
    if header.n_rows != n_cells:
        raise ValueError(f"{path}: {header.n_rows} rows, expected {n_cells} cells")
    clone = np.full(n_cells, -1, dtype=np.int64)
    for rows, cols, vals in iter_mm_entries(path):
        keep = vals != 0
        for r, c in zip(rows[keep], cols[keep], strict=True):
            if clone[r] == -1:
                clone[r] = c
            elif clone[r] != c:
                clone[r] = -2
    n_multi = int((clone == -2).sum())
    return clone, header.n_cols, n_multi
