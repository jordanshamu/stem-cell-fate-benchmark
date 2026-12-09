"""Metrics and clone-level bootstrap confidence intervals.

Every model outputs, for each day-2 cell, a probability for each mature fate. The truth
is the clone's observed fate distribution. Metrics:

- dominant_acc: does the top prediction match the clone's most common fate? (cells
  whose clone has a tie are left out). The paper's closest number: 60% in vitro.
- macro_f1: the same task, averaged over fates so rare fates count equally.
- log_loss: cross-entropy against the full fate distribution (lower is better). This is
  the metric hyperparameters are chosen on.
- nm_auroc / nm_pearson: neutrophil-vs-monocyte bias, the paper's benchmark task.
- ece: calibration of the top prediction (lower is better).

Sister cells are not independent, so confidence intervals resample clones, not cells.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .labels import dominant_fate, nm_bias

EPS = 1e-7
HIGHER_IS_BETTER = {
    "dominant_acc": True,
    "macro_f1": True,
    "log_loss": False,
    "nm_auroc": True,
    "nm_pearson": True,
    "ece": False,
}
METRIC_NAMES = list(HIGHER_IS_BETTER)


def normalize(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=np.float64), EPS, None)
    return P / P.sum(1, keepdims=True)


def log_loss(P: np.ndarray, Y: np.ndarray) -> float:
    return float(-(Y * np.log(normalize(P))).sum(1).mean())


def dominant_acc(P: np.ndarray, Y: np.ndarray) -> float:
    dom = dominant_fate(Y)
    m = dom >= 0
    if not m.any():
        return float("nan")
    return float((P[m].argmax(1) == dom[m]).mean())


def macro_f1(P: np.ndarray, Y: np.ndarray) -> float:
    dom = dominant_fate(Y)
    m = dom >= 0
    if not m.any():
        return float("nan")
    y_true, y_pred = dom[m], P[m].argmax(1)
    k = Y.shape[1]
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    scores = []
    for c in np.unique(y_true):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) form; ties get half."""
    positive = positive.astype(bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def predicted_nm_bias(P: np.ndarray, i_neu: int, i_mono: int) -> np.ndarray:
    P = normalize(P)
    return P[:, i_neu] / (P[:, i_neu] + P[:, i_mono])


def nm_auroc(P: np.ndarray, Y: np.ndarray, i_neu: int, i_mono: int) -> float:
    obs = nm_bias(Y, i_neu, i_mono)
    m = ~np.isnan(obs) & ~np.isclose(obs, 0.5)
    if not m.any():
        return float("nan")
    return auroc(predicted_nm_bias(P, i_neu, i_mono)[m], obs[m] > 0.5)


def nm_pearson(P: np.ndarray, Y: np.ndarray, i_neu: int, i_mono: int) -> float:
    obs = nm_bias(Y, i_neu, i_mono)
    m = ~np.isnan(obs)
    if m.sum() < 3:
        return float("nan")
    pred = predicted_nm_bias(P, i_neu, i_mono)[m]
    if np.std(pred) == 0 or np.std(obs[m]) == 0:
        return float("nan")
    return float(np.corrcoef(pred, obs[m])[0, 1])


def ece(P: np.ndarray, Y: np.ndarray, n_bins: int = 10) -> float:
    dom = dominant_fate(Y)
    m = dom >= 0
    if not m.any():
        return float("nan")
    Pn = normalize(P[m])
    conf = Pn.max(1)
    correct = (Pn.argmax(1) == dom[m]).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            total += sel.sum() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total / m.sum())


def compute_all(P: np.ndarray, Y: np.ndarray, i_neu: int, i_mono: int) -> dict[str, float]:
    return {
        "dominant_acc": dominant_acc(P, Y),
        "macro_f1": macro_f1(P, Y),
        "log_loss": log_loss(P, Y),
        "nm_auroc": nm_auroc(P, Y, i_neu, i_mono),
        "nm_pearson": nm_pearson(P, Y, i_neu, i_mono),
        "ece": ece(P, Y),
    }


class ClonePlan:
    """A fixed set of clone resamples, shared by every model so comparisons are paired."""

    def __init__(self, clones: np.ndarray, reps: int, seed: int):
        clones = np.asarray(clones)
        uniq, inverse = np.unique(clones, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.searchsorted(inverse[order], np.arange(uniq.size))
        ends = np.append(starts[1:], order.size)
        members = [order[s:e] for s, e in zip(starts, ends, strict=True)]
        rng = np.random.default_rng(seed)
        self.samples = []
        for _ in range(reps):
            pick = rng.integers(0, uniq.size, uniq.size)
            self.samples.append(np.concatenate([members[i] for i in pick]))
        self.n_clones = int(uniq.size)

    def interval(self, fn, *arrays) -> tuple[float, float]:
        vals = np.array([fn(*(a[idx] for a in arrays)) for idx in self.samples])
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return (float("nan"), float("nan"))
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _metric_fn(name: str, i_neu: int, i_mono: int):
    if name in ("nm_auroc", "nm_pearson"):
        f = nm_auroc if name == "nm_auroc" else nm_pearson
        return lambda P, Y: f(P, Y, i_neu, i_mono)
    return {"dominant_acc": dominant_acc, "macro_f1": macro_f1, "log_loss": log_loss, "ece": ece}[name]


def with_intervals(P, Y, plan: ClonePlan, i_neu: int, i_mono: int) -> dict:
    point = compute_all(P, Y, i_neu, i_mono)
    out = {}
    for name, value in point.items():
        lo, hi = plan.interval(_metric_fn(name, i_neu, i_mono), P, Y)
        out[name] = {"value": value, "ci95": [lo, hi]}
    return out


def paired_difference(PA, PB, Y, plan: ClonePlan, name: str, i_neu: int, i_mono: int) -> dict:
    """metric(A) - metric(B), with a 95% interval from the shared clone resamples, and
    the share of resamples in which A is better."""
    f = _metric_fn(name, i_neu, i_mono)
    point = f(PA, Y) - f(PB, Y)
    diffs = np.array([f(PA[idx], Y[idx]) - f(PB[idx], Y[idx]) for idx in plan.samples])
    diffs = diffs[~np.isnan(diffs)]
    better = diffs > 0 if HIGHER_IS_BETTER[name] else diffs < 0
    return {
        "metric": name,
        "difference": float(point),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "share_of_resamples_A_better": float(better.mean()),
    }
