"""Turn the raw files into the processed dataset every model reads.

Two streaming passes over the expression matrix:
1. Per-gene mean and variance over reference cells (training clones plus cells
   without a barcode), used to pick highly variable genes.
2. Extract those genes for every cell as log1p values in a sparse matrix.

Gene selection, gene medians for the tokenizer, and later the scaler and PCA are all
fitted on reference cells only, so nothing about validation or test clones leaks into
the features.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import io, labels, splits, tokenizer
from .config import config_hash


def select_hvg(
    mean: np.ndarray, var: np.ndarray, n_top: int, n_bins: int, min_mean: float
) -> tuple[np.ndarray, np.ndarray]:
    """Highly variable genes by normalized dispersion (the Seurat v1 / scanpy 'seurat'
    recipe): dispersion = var / mean on normalized counts, log-transformed, then
    z-scored within equal-width bins of log mean. Returns (sorted indices, z-scores)."""
    n = mean.size
    z = np.full(n, -np.inf)
    eligible = mean > min_mean
    if eligible.sum() < n_top:
        raise ValueError(f"only {int(eligible.sum())} genes pass min_mean; need {n_top}")
    disp = np.log(np.maximum(var[eligible], 1e-12) / mean[eligible])
    log_mean = np.log1p(mean[eligible])
    bins = pd.cut(log_mean, bins=n_bins, labels=False)
    z_e = np.zeros(disp.size)
    for b in np.unique(bins):
        sel = bins == b
        mu = disp[sel].mean()
        sd = disp[sel].std(ddof=1) if sel.sum() > 1 else 0.0
        z_e[sel] = (disp[sel] - mu) / sd if sd > 0 else 0.0
    z[eligible] = z_e
    order = np.lexsort((np.arange(n), -z))
    return np.sort(order[:n_top]), z


def _gene_moments(counts_path: Path, ref: np.ndarray, n_genes: int) -> dict:
    s = np.zeros(n_genes)
    ss = np.zeros(n_genes)
    cell_total = np.zeros(ref.size)
    for rows, cols, vals in io.iter_mm_entries(counts_path):
        cell_total += np.bincount(rows, weights=vals, minlength=ref.size)
        m = ref[rows]
        v = vals[m].astype(np.float64)
        s += np.bincount(cols[m], weights=v, minlength=n_genes)
        ss += np.bincount(cols[m], weights=v * v, minlength=n_genes)
    n_ref = int(ref.sum())
    mean = s / n_ref
    var = np.maximum(ss / n_ref - mean**2, 0.0) * n_ref / max(n_ref - 1, 1)
    return {"mean": mean, "var": var, "cell_total": cell_total}


def _extract_genes(counts_path: Path, keep_genes: np.ndarray, n_cells: int, n_genes: int):
    new_col = np.full(n_genes, -1, dtype=np.int64)
    new_col[keep_genes] = np.arange(keep_genes.size)
    r_parts, c_parts, v_parts = [], [], []
    for rows, cols, vals in io.iter_mm_entries(counts_path):
        nc = new_col[cols]
        m = (nc >= 0) & (vals > 0)
        r_parts.append(rows[m])
        c_parts.append(nc[m].astype(np.int32))
        v_parts.append(np.log1p(vals[m]).astype(np.float32))
    # concatenate one array at a time and drop its chunks, to keep peak memory low
    rows = np.concatenate(r_parts)
    r_parts.clear()
    cols = np.concatenate(c_parts)
    c_parts.clear()
    vals = np.concatenate(v_parts)
    v_parts.clear()
    X = sp.coo_matrix((vals, (rows, cols)), shape=(n_cells, keep_genes.size)).tocsr()
    del rows, cols, vals
    X.sum_duplicates()
    return X.astype(np.float32, copy=False)


def prepare(cfg: dict, raw_dir: Path, out_dir: Path, results_dir: Path) -> dict:
    t0 = time.time()
    files = {k: raw_dir / v for k, v in cfg["data"]["files"].items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    obs = io.read_metadata(files["metadata"], cfg["metadata_columns"])
    undiff = cfg["labels"]["undiff_label"]
    if undiff not in set(obs["annotation"]):
        raise ValueError(
            f"no cell is annotated {undiff!r}; annotations found: {sorted(obs['annotation'].unique())}"
        )
    genes = io.read_gene_names(files["genes"])
    header = io.read_mm_header(files["counts"])
    if (header.n_rows, header.n_cols) != (len(obs), len(genes)):
        raise ValueError(
            f"counts matrix is {header.n_rows} x {header.n_cols}, but metadata has "
            f"{len(obs)} cells and the gene list has {len(genes)} genes"
        )

    clone_of_cell, n_clones, n_multi = io.read_clone_assignments(files["clones"], len(obs))
    sc = cfg["splits"]
    buckets, clone_split = splits.assign_clone_splits(
        n_clones, sc["salt"], sc["train_buckets"], sc["val_buckets"]
    )
    obs["clone"] = clone_of_cell
    obs["split"] = splits.cell_splits(clone_of_cell, clone_split)
    ref = splits.reference_mask(obs["split"].to_numpy())

    t1 = time.time()
    moments = _gene_moments(files["counts"], ref, len(genes))
    fc = cfg["features"]
    hvg, z = select_hvg(moments["mean"], moments["var"], fc["n_genes"], fc["n_bins"], fc["min_mean"])
    t2 = time.time()
    X = _extract_genes(files["counts"], hvg, len(obs), len(genes))
    medians = tokenizer.nonzero_medians(X, np.flatnonzero(ref))
    t3 = time.time()

    lc = cfg["labels"]
    counts, fate_names = labels.clone_fate_counts(obs, n_clones, lc["fate_times"], lc["undiff_label"])
    table = labels.labeled_cells(
        obs,
        counts,
        fate_names,
        origin_time=lc["origin_time"],
        undiff_label=lc["undiff_label"],
        require_undiff=lc["require_undiff_at_origin"],
        min_mature=lc["min_mature_relatives"],
        neutrophil_label=lc["neutrophil_label"],
        monocyte_label=lc["monocyte_label"],
    )

    gene_table = pd.DataFrame(
        {
            "gene": [genes[i] for i in hvg],
            "raw_index": hvg,
            "mean": moments["mean"][hvg],
            "var": moments["var"][hvg],
            "dispersion_z": z[hvg],
            "nonzero_median": medians,
        }
    )
    sp.save_npz(out_dir / "X.npz", X, compressed=True)
    obs.to_csv(out_dir / "obs.csv.gz", index_label="cell")
    gene_table.to_csv(out_dir / "genes.csv", index=False)
    table.to_csv(out_dir / "labels.csv.gz", index=False)
    pd.DataFrame(
        {"clone": np.arange(n_clones), "bucket": buckets, "split": clone_split}
    ).to_csv(out_dir / "clone_splits.csv", index=False)
    (out_dir / "fates.json").write_text(json.dumps(fate_names))

    totals = moments["cell_total"]
    nnz_per_cell = np.diff(X.indptr)
    summary = {
        "n_cells": len(obs),
        "n_genes_raw": len(genes),
        "n_gene_names_repeated_in_source": io.count_repeated_names(files["genes"]),
        "n_genes_selected": int(hvg.size),
        "n_clones": int(n_clones),
        "n_cells_in_a_clone": int((clone_of_cell >= 0).sum()),
        "n_cells_in_multiple_clones": n_multi,
        "n_reference_cells": int(ref.sum()),
        "cells_by_split": obs["split"].value_counts().sort_index().to_dict(),
        "cells_by_time": {str(k): int(v) for k, v in obs["time"].value_counts().sort_index().items()},
        "annotation_counts": obs["annotation"].value_counts().sort_index().to_dict(),
        "fates": fate_names,
        "labeled_day2_cells": table["split"].value_counts().sort_index().to_dict(),
        "labeled_day2_clones": table.groupby("split")["clone"].nunique().sort_index().to_dict(),
        "dominant_fate_counts": {
            split: {
                ("tie" if k == -1 else fate_names[k]): int(v)
                for k, v in grp["dominant"].value_counts().sort_index().items()
            }
            for split, grp in table.groupby("split")
        },
        "labeled_with_nm_output": table.groupby("split")["nm_bias"].apply(lambda s: int(s.notna().sum())).to_dict(),
        "cell_total_normalized_counts": {
            "median": float(np.median(totals)),
            "p05": float(np.percentile(totals, 5)),
            "p95": float(np.percentile(totals, 95)),
        },
        "selected_genes_detected_per_cell": {
            "median": float(np.median(nnz_per_cell)),
            "p05": float(np.percentile(nnz_per_cell, 5)),
            "p95": float(np.percentile(nnz_per_cell, 95)),
        },
        "split_manifest": splits.split_manifest(clone_split, buckets, sc["salt"]),
        "config_hash": config_hash(cfg),
        "seconds": {
            "read_and_split": round(t1 - t0, 1),
            "pass1_gene_moments": round(t2 - t1, 1),
            "pass2_extract": round(t3 - t2, 1),
            "total": round(time.time() - t0, 1),
        },
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_prepared(out_dir: Path) -> dict:
    X = sp.load_npz(out_dir / "X.npz").tocsr()
    obs = pd.read_csv(out_dir / "obs.csv.gz", index_col="cell")
    genes = pd.read_csv(out_dir / "genes.csv")
    table = pd.read_csv(out_dir / "labels.csv.gz")
    fate_names = json.loads((out_dir / "fates.json").read_text())
    summary = json.loads((out_dir / "prepare_summary.json").read_text())
    return {"X": X, "obs": obs, "genes": genes, "labels": table, "fates": fate_names, "summary": summary}
