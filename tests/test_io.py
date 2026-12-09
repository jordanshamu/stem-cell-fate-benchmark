import gzip

import numpy as np
import pytest

from fatebench import io


def write(path, text):
    with gzip.open(path, "wt") as fh:
        fh.write(text)
    return path


def test_header_skips_comments(tmp_path):
    p = write(tmp_path / "m.mtx.gz", "%%MatrixMarket matrix coordinate real general\n% a\n% b\n3 4 2\n1 1 1.5\n3 4 2\n")
    h = io.read_mm_header(p)
    assert (h.field, h.n_rows, h.n_cols, h.nnz, h.n_header_lines) == ("real", 3, 4, 2, 4)


def test_entries_are_zero_based(tmp_path):
    text = "%%MatrixMarket matrix coordinate real general\n3 4 3\n1 1 1.5\n3 4 2\n2  2 0.25\n"
    p = write(tmp_path / "m.mtx.gz", text)
    rows, cols, vals = next(io.iter_mm_entries(p))
    assert rows.tolist() == [0, 2, 1]
    assert cols.tolist() == [0, 3, 1]
    assert np.allclose(vals, [1.5, 2.0, 0.25])


def test_pattern_matrix_gets_ones(tmp_path):
    p = write(tmp_path / "m.mtx.gz", "%%MatrixMarket matrix coordinate pattern general\n2 2 2\n1 2\n2 1\n")
    _, _, vals = next(io.iter_mm_entries(p))
    assert vals.tolist() == [1.0, 1.0]


def test_entry_count_must_match_header(tmp_path):
    p = write(tmp_path / "m.mtx.gz", "%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 1\n2 2 1\n")
    with pytest.raises(ValueError, match="header says 3"):
        list(io.iter_mm_entries(p))


def test_out_of_range_index_fails(tmp_path):
    p = write(tmp_path / "m.mtx.gz", "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1\n")
    with pytest.raises(ValueError, match="out of range"):
        list(io.iter_mm_entries(p))


def test_symmetric_matrix_rejected(tmp_path):
    p = write(tmp_path / "m.mtx.gz", "%%MatrixMarket matrix coordinate real symmetric\n2 2 1\n1 1 1\n")
    with pytest.raises(ValueError, match="general"):
        io.read_mm_header(p)


COLS = {"time": "Time point", "annotation": "Cell type annotation"}


def test_metadata_renames_and_casts_time(tmp_path):
    p = write(tmp_path / "meta.txt.gz", "Time point\tCell type annotation\tOther\n2.0\tundiff\tx\n6.0\tMonocyte\ty\n")
    df = io.read_metadata(p, COLS)
    assert list(df.columns) == ["time", "annotation"]
    assert df["time"].tolist() == [2, 6]


def test_metadata_missing_column(tmp_path):
    p = write(tmp_path / "meta.txt.gz", "Time point\tWrong\n2\tundiff\n")
    with pytest.raises(ValueError, match="missing columns"):
        io.read_metadata(p, COLS)


def test_clone_assignments(tmp_path):
    # cell 0 -> clone 1; cell 1 -> clones 0 and 2 (ambiguous); cell 2 -> none; cell 3 -> clone 0
    p = write(tmp_path / "c.mtx.gz",
              "%%MatrixMarket matrix coordinate integer general\n4 3 4\n1 2 1\n2 1 1\n2 3 1\n4 1 1\n")
    clone, n_clones, n_multi = io.read_clone_assignments(p, 4)
    assert clone.tolist() == [1, -2, -1, 0]
    assert (n_clones, n_multi) == (3, 1)
    with pytest.raises(ValueError, match="expected 5 cells"):
        io.read_clone_assignments(p, 5)


def test_repeated_gene_names_made_unique(tmp_path):
    p = write(tmp_path / "g.txt.gz", "Actb\nGapdh\nActb\nActb\n")
    assert io.read_gene_names(p) == ["Actb", "Gapdh", "Actb-1", "Actb-2"]
