import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from hdfs_log_anomaly.bootstrap import bootstrap_ci, paired_diff_ci


@pytest.fixture
def noisy():
    """1000 sessions, 5% anomalous, scores that separate the classes only partly."""
    rng = np.random.default_rng(0)
    y = np.array([1] * 50 + [0] * 950)
    score = np.round(rng.normal(loc=y * 1.5), 1)  # rounding creates tied scores
    return y, score


def test_perfect_predictor_gives_interval_of_one():
    y = np.array([0] * 90 + [1] * 10)
    score = y + 0.1 * np.arange(100) / 100
    ci = bootstrap_ci(y, score, threshold=1.0, n_boot=50)
    for metric in ("f1", "pr_auc"):
        assert ci[metric] == {"point": 1.0, "low": 1.0, "high": 1.0}


def test_point_estimate_matches_sklearn(noisy):
    y, score = noisy
    ci = bootstrap_ci(y, score, threshold=0.8, n_boot=10)
    assert ci["f1"]["point"] == pytest.approx(f1_score(y, score >= 0.8))
    assert ci["pr_auc"]["point"] == pytest.approx(average_precision_score(y, score))


def test_interval_contains_point_estimate(noisy):
    y, score = noisy
    ci = bootstrap_ci(y, score, threshold=0.8, n_boot=200)
    for metric in ("f1", "pr_auc"):
        assert ci[metric]["low"] <= ci[metric]["point"] <= ci[metric]["high"]
        assert ci[metric]["low"] < ci[metric]["high"]


def test_same_seed_gives_same_result(noisy):
    y, score = noisy
    assert bootstrap_ci(y, score, 0.8, n_boot=50, seed=7) == bootstrap_ci(
        y, score, 0.8, n_boot=50, seed=7
    )


def test_paired_diff_of_model_with_itself_is_zero(noisy):
    y, score = noisy
    diff = paired_diff_ci(y, score, 0.8, score, 0.8, n_boot=50)
    for metric in ("f1", "pr_auc"):
        assert diff[metric] == {"point": 0.0, "low": 0.0, "high": 0.0}
