"""Gene scaling and PCA, fitted on reference cells only (training clones plus cells
without a barcode). PCA here plays the same role pretraining plays for the transformer:
an unsupervised summary learned from unlabeled cells."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA


class GeneScaler:
    def __init__(self, clip: float = 10.0):
        self.clip = clip

    def fit(self, X_dense: np.ndarray) -> GeneScaler:
        self.mean_ = X_dense.mean(0)
        sd = X_dense.std(0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X_dense: np.ndarray) -> np.ndarray:
        Z = (X_dense - self.mean_) / self.std_
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)


def reference_sample(ref_rows: np.ndarray, n: int, seed: int) -> np.ndarray:
    if ref_rows.size <= n:
        return np.sort(ref_rows)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(ref_rows, size=n, replace=False))


def dense_rows(X: sp.csr_matrix, rows: np.ndarray) -> np.ndarray:
    return np.asarray(X[rows].toarray(), dtype=np.float32)


class Features:
    """Scaled genes and PCs for any set of rows, with both fitted on a reference sample."""

    def __init__(self, X: sp.csr_matrix, ref_rows: np.ndarray, n_pcs: int, sample: int, seed: int):
        self.X = X
        fit_rows = reference_sample(ref_rows, sample, seed)
        D = dense_rows(X, fit_rows)
        self.scaler = GeneScaler().fit(D)
        Z = self.scaler.transform(D)
        n_pcs = min(n_pcs, Z.shape[0] - 1, Z.shape[1])
        self.pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=seed).fit(Z)
        self.fit_rows = fit_rows

    def genes(self, rows: np.ndarray) -> np.ndarray:
        return self.scaler.transform(dense_rows(self.X, rows))

    def pcs(self, rows: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.genes(rows)).astype(np.float32)
