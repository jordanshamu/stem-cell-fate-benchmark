"""A tiny synthetic dataset in the exact file formats of the real one.

Used only by the tests and the CI smoke run, to exercise every step of the pipeline in
seconds. No number in the README comes from it. It has a planted signal (day-2 cells
lean slightly toward their clone's fate program) so the smoke run can check that a
trained model beats the prior, and a few awkward cases the real data also has: cells
without a barcode, a cell carrying two barcodes, day-2 cells that are already mature,
tied fates, and clones whose later cells are all undifferentiated.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

FATES = ["Neutrophil", "Monocyte", "Baso", "Erythroid"]
UNDIFF = "Undifferentiated"  # the label the real metadata file uses


def _write_mtx(path: Path, rows, cols, vals, shape, field: str) -> None:
    with gzip.open(path, "wt") as fh:
        fh.write(f"%%MatrixMarket matrix coordinate {field} general\n")
        fh.write("% written by fatebench.fixture\n")
        fh.write(f"{shape[0]} {shape[1]} {len(rows)}\n")
        for r, c, v in zip(rows, cols, vals, strict=True):
            fh.write(f"{r + 1} {c + 1} {v:.6g}\n" if field == "real" else f"{r + 1} {c + 1} {int(v)}\n")


def write_fixture(out_dir: str | Path, seed: int = 0, n_clones: int = 90, n_genes: int = 300) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_prog = 12  # genes per fate program
    programs = {f: np.arange(i * n_prog, (i + 1) * n_prog) for i, f in enumerate(FATES)}
    base = rng.gamma(0.6, 1.0, n_genes) * 0.6

    cells = []  # (time, annotation, clone or None, primed fate or None)
    for c in range(n_clones):
        main = rng.choice(len(FATES), p=[0.45, 0.3, 0.15, 0.1])
        mixed = rng.random() < 0.3
        n_d2 = rng.integers(1, 4)
        for _ in range(n_d2):
            cells.append((2, UNDIFF, c, FATES[main]))
        if rng.random() < 0.1:
            cells.append((2, FATES[main], c, FATES[main]))  # already mature on day 2
        if c % 17 == 5:
            n_late = 2
            late = [UNDIFF, UNDIFF]  # no mature output: unlabeled clone
        else:
            n_late = rng.integers(1, 6)
            late = []
            for _ in range(n_late):
                if mixed and rng.random() < 0.45:
                    late.append(FATES[rng.integers(len(FATES))])
                elif rng.random() < 0.15:
                    late.append(UNDIFF)
                else:
                    late.append(FATES[main])
        for a in late:
            cells.append((int(rng.choice([4, 6])), a, c, None if a == UNDIFF else a))
    for _ in range(150):  # no barcode
        t = int(rng.choice([2, 4, 6]))
        a = UNDIFF if t == 2 or rng.random() < 0.5 else FATES[rng.integers(len(FATES))]
        cells.append((t, a, None, None if a == UNDIFF else a))
    order = rng.permutation(len(cells))
    cells = [cells[i] for i in order]
    n_cells = len(cells)

    rows, cols, vals = [], [], []
    for i, (_t, annot, _c, primed) in enumerate(cells):
        rate = base.copy()
        if annot != UNDIFF:
            rate[programs[annot]] += 4.0
        elif primed is not None:
            rate[programs[primed]] += 0.9
        counts = rng.poisson(rate * 3.0)
        total = counts.sum()
        nz = np.flatnonzero(counts)
        norm = counts[nz] / max(total, 1) * 1000.0
        rows.extend([i] * nz.size)
        cols.extend(nz.tolist())
        vals.extend(norm.tolist())
    _write_mtx(out / "stateFate_inVitro_normed_counts.mtx.gz", rows, cols, vals, (n_cells, n_genes), "real")

    with gzip.open(out / "stateFate_inVitro_gene_names.txt.gz", "wt") as fh:
        for g in range(n_genes):
            fh.write(f"Gene{g:03d}\n")

    c_rows, c_cols = [], []
    for i, (_t, _a, c, _p) in enumerate(cells):
        if c is not None:
            c_rows.append(i)
            c_cols.append(c)
    multi_cell = next(i for i, (_t, _a, c, _p) in enumerate(cells) if c is not None)
    c_rows.append(multi_cell)
    c_cols.append((cells[multi_cell][2] + 1) % n_clones)
    _write_mtx(
        out / "stateFate_inVitro_clone_matrix.mtx.gz",
        c_rows,
        c_cols,
        [1] * len(c_rows),
        (n_cells, n_clones),
        "integer",
    )

    with gzip.open(out / "stateFate_inVitro_metadata.txt.gz", "wt") as fh:
        fh.write(
            "Library\tCell barcode\tTime point\tStarting population\tCell type annotation"
            "\tWell\tSPRING-x\tSPRING-y\n"
        )
        for i, (t, a, _c, _p) in enumerate(cells):
            well = 0 if t == 2 else int(rng.integers(1, 3))
            pop = "Lin-Kit+Sca1+" if i % 2 else "Lin-Kit+Sca1-"
            x, y = rng.normal(size=2) * 100
            fh.write(f"d{t}_{i % 3}\tCELL{i:05d}\t{t}.0\t{pop}\t{a}\t{well}\t{x:.2f}\t{y:.2f}\n")
    return out
