import hashlib

import numpy as np
import pandas as pd
import pytest

from fatebench import labels, splits

FATES_KW = dict(origin_time=2, undiff_label="undiff", require_undiff=True, min_mature=1,
                neutrophil_label="Neutrophil", monocyte_label="Monocyte")


def toy_obs():
    rows = [
        # clone 0: two day-2 cells, later Neu, Neu, Mono, undiff -> fractions Mono 1/3, Neu 2/3
        (2, "undiff", 0, "train"), (2, "undiff", 0, "train"),
        (4, "Neutrophil", 0, "train"), (6, "Neutrophil", 0, "train"),
        (6, "Monocyte", 0, "train"), (4, "undiff", 0, "train"),
        # clone 1: a day-2 cell that is already mature (excluded), a day-2 undiff cell,
        # later one Baso -> fate Baso only
        (2, "Neutrophil", 1, "val"), (2, "undiff", 1, "val"), (6, "Baso", 1, "val"),
        # clone 2: later cells all undifferentiated -> no label
        (2, "undiff", 2, "test"), (4, "undiff", 2, "test"),
        # no barcode
        (2, "undiff", -1, "none"), (6, "Monocyte", -1, "none"),
    ]
    return pd.DataFrame(rows, columns=["time", "annotation", "clone", "split"])


def test_clone_fate_counts_by_hand():
    counts, names = labels.clone_fate_counts(toy_obs(), 3, [4, 6], "undiff")
    assert names == ["Baso", "Monocyte", "Neutrophil"]
    assert counts.tolist() == [[0, 1, 2], [1, 0, 0], [0, 0, 0]]


def test_labeled_cells_by_hand():
    obs = toy_obs()
    counts, names = labels.clone_fate_counts(obs, 3, [4, 6], "undiff")
    t = labels.labeled_cells(obs, counts, names, **FATES_KW)
    assert t["cell"].tolist() == [0, 1, 7]  # clone 1's mature day-2 cell and clone 2 are out
    assert np.allclose(t[["y_Baso", "y_Monocyte", "y_Neutrophil"]].to_numpy()[0], [0, 1 / 3, 2 / 3])
    assert t["dominant"].tolist() == [2, 2, 0]
    assert np.isclose(t["nm_bias"].iloc[0], 2 / 3)
    assert np.isnan(t["nm_bias"].iloc[2])  # clone 1 made neither neutrophils nor monocytes
    assert t["n_mature"].tolist() == [3, 3, 1]


def test_require_undiff_off_keeps_mature_day2_cells():
    obs = toy_obs()
    counts, names = labels.clone_fate_counts(obs, 3, [4, 6], "undiff")
    t = labels.labeled_cells(obs, counts, names, **{**FATES_KW, "require_undiff": False})
    assert 6 in t["cell"].tolist()


def test_dominant_fate_ties():
    Y = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    assert labels.dominant_fate(Y).tolist() == [-1, 2]


def test_missing_fate_label_fails():
    obs = toy_obs()
    counts, names = labels.clone_fate_counts(obs, 3, [4, 6], "undiff")
    with pytest.raises(ValueError, match="Eosinophil"):
        labels.labeled_cells(obs, counts, names, **{**FATES_KW, "neutrophil_label": "Eosinophil"})


def test_clone_bucket_is_the_documented_hash():
    expected = int(hashlib.sha256(b"fatebench-v1:42").hexdigest()[:8], 16) % 100
    assert splits.clone_bucket(42, "fatebench-v1") == expected


def test_split_proportions_on_many_clones():
    _, split = splits.assign_clone_splits(20000, "fatebench-v1", 60, 20)
    shares = {s: (split == s).mean() for s in ("train", "val", "test")}
    assert abs(shares["train"] - 0.6) < 0.02 and abs(shares["val"] - 0.2) < 0.02


def test_cell_splits_and_reference_mask():
    clone_of_cell = np.array([0, 1, -1, -2, 2])
    cs = splits.cell_splits(clone_of_cell, np.array(["train", "val", "test"]))
    assert cs.tolist() == ["train", "val", "none", "multi", "test"]
    assert splits.reference_mask(cs).tolist() == [True, False, True, False, False]


def test_prepared_fixture_has_no_clone_in_two_splits(prepared):
    t = prepared["labels"]
    assert t.groupby("clone")["split"].nunique().max() == 1
    obs = prepared["obs"]
    ref = splits.reference_mask(obs["split"].to_numpy())
    held_out_clones = set(t.loc[t["split"].isin(["val", "test"]), "clone"])
    assert not set(obs.loc[ref, "clone"]) & held_out_clones


def test_prepared_fixture_labels_sum_to_one(prepared):
    Y = labels.label_matrix(prepared["labels"], prepared["fates"])
    assert np.allclose(Y.sum(1), 1.0)
