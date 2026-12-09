"""The answer key, built from lineage barcodes alone.

A day-2 cell's fate is what its clone-mates became on days 4 and 6. For each clone we
count the mature cell types among its later cells. Each labeled day-2 cell gets its
clone's fate distribution (the fractions), the dominant fate (or none if two fates tie),
and its neutrophil-vs-monocyte bias. No model output is involved anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clone_fate_counts(
    obs: pd.DataFrame,
    n_clones: int,
    fate_times: list[int],
    undiff_label: str,
) -> tuple[np.ndarray, list[str]]:
    """Counts of mature types among each clone's cells at the fate time points.

    Returns (counts [n_clones, n_fates], fate_names). Fate names are sorted so the
    class order never depends on row order.
    """
    later = obs["time"].isin(fate_times) & (obs["annotation"] != undiff_label) & (obs["clone"] >= 0)
    fate_names = sorted(obs.loc[later, "annotation"].unique().tolist())
    index = {name: k for k, name in enumerate(fate_names)}
    counts = np.zeros((n_clones, len(fate_names)), dtype=np.int64)
    clones = obs.loc[later, "clone"].to_numpy()
    ks = obs.loc[later, "annotation"].map(index).to_numpy()
    np.add.at(counts, (clones, ks), 1)
    return counts, fate_names


def dominant_fate(Y: np.ndarray) -> np.ndarray:
    """Index of the largest entry per row, or -1 when the top value is tied."""
    top = Y.max(1, keepdims=True)
    n_top = (np.isclose(Y, top)).sum(1)
    dom = Y.argmax(1)
    return np.where(n_top == 1, dom, -1)


def nm_bias(Y: np.ndarray, i_neu: int, i_mono: int) -> np.ndarray:
    """Neutrophil share of a clone's neutrophil+monocyte output; NaN if it made neither."""
    total = Y[:, i_neu] + Y[:, i_mono]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, Y[:, i_neu] / total, np.nan)


def labeled_cells(
    obs: pd.DataFrame,
    counts: np.ndarray,
    fate_names: list[str],
    origin_time: int,
    undiff_label: str,
    require_undiff: bool,
    min_mature: int,
    neutrophil_label: str,
    monocyte_label: str,
) -> pd.DataFrame:
    """One row per day-2 cell whose clone produced at least ``min_mature`` mature cells
    on the fate days. Columns: cell, clone, split, n_mature, dominant, nm_bias and one
    ``y_<fate>`` column per fate holding the clone's fate fraction."""
    for label in (neutrophil_label, monocyte_label):
        if label not in fate_names:
            raise ValueError(f"fate label {label!r} not found; fates are {fate_names}")
    origin = (obs["time"] == origin_time) & (obs["clone"] >= 0)
    if require_undiff:
        origin &= obs["annotation"] == undiff_label
    cells = obs.loc[origin]
    n_mature = counts[cells["clone"].to_numpy()].sum(1)
    cells = cells.loc[n_mature >= min_mature]
    c = counts[cells["clone"].to_numpy()].astype(np.float64)
    Y = c / c.sum(1, keepdims=True)
    out = pd.DataFrame(
        {
            "cell": cells.index.to_numpy(),
            "clone": cells["clone"].to_numpy(),
            "split": cells["split"].to_numpy(),
            "n_mature": c.sum(1).astype(int),
            "dominant": dominant_fate(Y),
            "nm_bias": nm_bias(Y, fate_names.index(neutrophil_label), fate_names.index(monocyte_label)),
        }
    )
    for k, name in enumerate(fate_names):
        out[f"y_{name}"] = Y[:, k]
    return out.reset_index(drop=True)


def label_matrix(table: pd.DataFrame, fate_names: list[str]) -> np.ndarray:
    return table[[f"y_{f}" for f in fate_names]].to_numpy(dtype=np.float64)
