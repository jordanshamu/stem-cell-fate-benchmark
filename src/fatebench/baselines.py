"""Simple baselines. Each one predicts a fate distribution for every cell.

The labels are distributions (a clone can make neutrophils and monocytes), so logistic
regression is trained on soft labels: each cell is repeated once per fate its clone made,
weighted by that fate's share. This is ordinary multinomial logistic regression whose
loss is exactly the soft cross-entropy.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def prior_predict(Y_train: np.ndarray, n: int) -> np.ndarray:
    return np.tile(Y_train.mean(0), (n, 1))


def expand_soft_labels(X: np.ndarray, Y: np.ndarray):
    rows, ks = np.nonzero(Y > 0)
    return X[rows], ks, Y[rows, ks]


class SoftLogReg:
    def __init__(self, C: float, max_iter: int):
        self.C = C
        self.max_iter = max_iter
        self.converged = True

    def fit(self, X: np.ndarray, Y: np.ndarray) -> SoftLogReg:
        Xe, ye, we = expand_soft_labels(X, Y)
        self.n_fates = Y.shape[1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.model = LogisticRegression(C=self.C, max_iter=self.max_iter)
            self.model.fit(Xe, ye, sample_weight=we)
        self.converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        P = np.zeros((X.shape[0], self.n_fates))
        P[:, self.model.classes_] = self.model.predict_proba(X)
        return P


def knn_predict(
    Z_train: np.ndarray, Y_train: np.ndarray, Z_query: np.ndarray, k: int, alpha: float = 1.0
) -> np.ndarray:
    """Average the fate distributions of the k nearest training cells, shrunk toward the
    training prior by ``alpha`` pseudo-neighbors so no fate gets probability zero."""
    k = min(k, Z_train.shape[0])
    nn = NearestNeighbors(n_neighbors=k).fit(Z_train)
    idx = nn.kneighbors(Z_query, return_distance=False)
    prior = Y_train.mean(0)
    return (Y_train[idx].sum(1) + alpha * prior) / (k + alpha)
