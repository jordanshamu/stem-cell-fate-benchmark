import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from fatebench import metrics


def test_log_loss_by_hand():
    Y = np.array([[1.0, 0.0], [0.5, 0.5]])
    P = np.array([[0.8, 0.2], [0.5, 0.5]])
    expected = (-np.log(0.8) - np.log(0.5)) / 2
    assert metrics.log_loss(P, Y) == pytest.approx(expected)


def test_dominant_accuracy_skips_ties():
    Y = np.array([[1, 0, 0], [0.5, 0.5, 0], [0, 0.2, 0.8]])
    P = np.array([[0.9, 0.1, 0], [0.1, 0.1, 0.8], [0.6, 0.1, 0.3]])
    assert metrics.dominant_acc(P, Y) == pytest.approx(0.5)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    Y = np.eye(4)[rng.integers(0, 4, 300)]
    P = rng.random((300, 4))
    expected = f1_score(Y.argmax(1), P.argmax(1), average="macro")
    assert metrics.macro_f1(P, Y) == pytest.approx(expected)


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.random(200) < 0.4
    s = np.round(rng.random(200), 1)  # many ties
    assert metrics.auroc(s, y) == pytest.approx(roc_auc_score(y, s))


def test_nm_metrics_by_hand():
    # fates: [Monocyte, Neutrophil, Other]; neutrophil index 1, monocyte index 0
    Y = np.array([[0.0, 1.0, 0], [1.0, 0.0, 0], [0.25, 0.75, 0], [0, 0, 1.0], [0.5, 0.5, 0]])
    P = np.array([[0.2, 0.6, 0.2], [0.6, 0.2, 0.2], [0.3, 0.3, 0.4], [0.1, 0.1, 0.8], [0.4, 0.4, 0.2]])
    # cell 3 made neither; cell 4 is exactly 0.5 and is left out of the AUROC only
    assert metrics.nm_auroc(P, Y, 1, 0) == pytest.approx(1.0)
    pred = np.array([0.75, 0.25, 0.5, 0.5])
    obs = np.array([1.0, 0.0, 0.75, 0.5])
    assert metrics.nm_pearson(P, Y, 1, 0) == pytest.approx(np.corrcoef(pred, obs)[0, 1])


def test_ece_by_hand():
    Y = np.eye(2)[[0, 0, 1, 1]]
    P = np.array([[0.9, 0.1]] * 4)  # confidence 0.9 everywhere, half right
    assert metrics.ece(P, Y) == pytest.approx(0.4)
    P_ok = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert metrics.ece(P_ok, Y) == pytest.approx(0.0, abs=1e-6)


def test_clone_plan_keeps_clones_whole():
    clones = np.array([5, 5, 5, 7, 9, 9])
    plan = metrics.ClonePlan(clones, reps=50, seed=0)
    assert plan.n_clones == 3
    for idx in plan.samples:
        picked = clones[idx]
        for c, n in zip(*np.unique(picked, return_counts=True), strict=True):
            assert n % (clones == c).sum() == 0  # each clone comes with all of its cells


def test_paired_difference_of_identical_models_is_zero():
    rng = np.random.default_rng(2)
    Y = np.eye(3)[rng.integers(0, 3, 60)]
    P = rng.dirichlet(np.ones(3), 60)
    plan = metrics.ClonePlan(np.arange(60) // 3, reps=100, seed=0)
    d = metrics.paired_difference(P, P, Y, plan, "log_loss", 0, 1)
    assert d["difference"] == 0 and d["ci95"] == [0.0, 0.0]


def test_interval_contains_point_estimate():
    rng = np.random.default_rng(3)
    Y = np.eye(3)[rng.integers(0, 3, 300)]
    P = 0.6 * Y + 0.4 * rng.dirichlet(np.ones(3), 300)
    plan = metrics.ClonePlan(np.arange(300) // 4, reps=200, seed=0)
    out = metrics.with_intervals(P, Y, plan, 0, 1)
    lo, hi = out["dominant_acc"]["ci95"]
    assert lo <= out["dominant_acc"]["value"] <= hi
