"""Rank-value encoding of a cell, following Geneformer (Theodoris et al., Nature 2023).

A cell becomes a sequence of gene tokens, ordered from most to least expressed.
Each gene's expression is first divided by that gene's non-zero median across the
pretraining corpus, so genes that are high in every cell (housekeeping genes) move
down the list and genes that are unusually high in this cell move up.

The sequence keeps only the top ``context_length`` genes. Expression values are not
given to the model; the order carries them.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

PAD = 0
MASK = 1
EMPTY = 2  # used when a cell has no detected genes, so attention always has one token
N_SPECIAL = 3


def gene_token(gene_index: np.ndarray | int) -> np.ndarray | int:
    """Token id for a gene column index."""
    return gene_index + N_SPECIAL


def nonzero_medians(X_log1p: sp.csr_matrix, rows: np.ndarray | None = None) -> np.ndarray:
    """Median of each gene's non-zero normalized expression (not log) over ``rows``.

    Genes never detected in ``rows`` get a median of 1.0, which leaves them unscaled.
    """
    X = X_log1p if rows is None else X_log1p[rows]
    csc = X.tocsc()
    med = np.ones(csc.shape[1], dtype=np.float64)
    for j in range(csc.shape[1]):
        vals = csc.data[csc.indptr[j] : csc.indptr[j + 1]]
        if vals.size:
            med[j] = float(np.median(np.expm1(vals)))
    return med


def rank_tokens(
    X_log1p: sp.csr_matrix, medians: np.ndarray, context_length: int
) -> np.ndarray:
    """Encode each row of a CSR matrix of log1p expression as gene tokens.

    Returns an int32 array of shape (n_cells, context_length), padded with PAD.
    Ties are broken by gene index so the encoding is deterministic.
    """
    if not sp.isspmatrix_csr(X_log1p):
        X_log1p = sp.csr_matrix(X_log1p)
    n = X_log1p.shape[0]
    out = np.full((n, context_length), PAD, dtype=np.int32)
    indptr, indices, data = X_log1p.indptr, X_log1p.indices, X_log1p.data
    for i in range(n):
        lo, hi = indptr[i], indptr[i + 1]
        genes = indices[lo:hi]
        vals = data[lo:hi]
        keep = vals > 0
        genes, vals = genes[keep], vals[keep]
        if genes.size == 0:
            out[i, 0] = EMPTY
            continue
        score = np.expm1(vals.astype(np.float64)) / medians[genes]
        # lexsort sorts by the last key first: descending score, then ascending gene index
        order = np.lexsort((genes, -score))[:context_length]
        out[i, : order.size] = gene_token(genes[order])
    return out
