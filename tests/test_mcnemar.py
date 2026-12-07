import numpy as np
import pytest

from hdfs_log_anomaly.mcnemar import holm, mcnemar


def test_mcnemar_no_disagreement_gives_p_one():
    y = [0, 0, 1, 1]
    pred = [0, 0, 1, 1]
    result = mcnemar(y, pred, pred)
    assert result["n_disagree"] == 0
    assert result["p_value"] == 1.0


def test_mcnemar_counts_only_disagreements_in_correctness():
    # Session-wise: both right, a only, b only, both wrong.
    y = np.array([1, 1, 1, 1])
    pred_a = np.array([1, 1, 0, 0])
    pred_b = np.array([1, 0, 1, 0])
    result = mcnemar(y, pred_a, pred_b)
    assert result["n_a_only"] == 1
    assert result["n_b_only"] == 1
    assert result["n_disagree"] == 2
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_rejects_when_one_model_wins_every_disagreement():
    y = np.array([1] * 20)
    pred_a = np.ones(20, dtype=int)
    pred_b = np.zeros(20, dtype=int)
    result = mcnemar(y, pred_a, pred_b)
    assert result["n_a_only"] == 20
    assert result["n_b_only"] == 0
    assert result["p_value"] < 0.001


def test_holm_keeps_order_and_never_decreases_ranked_values():
    raw = [0.04, 0.01, 0.03, 0.20]
    adjusted = holm(raw)
    assert adjusted[1] == pytest.approx(0.04)  # 0.01 * 4
    assert adjusted[2] == pytest.approx(0.09)  # 0.03 * 3
    assert adjusted[0] == pytest.approx(0.09)  # 0.04 * 2, raised to previous
    assert adjusted[3] == pytest.approx(0.20)  # 0.20 * 1
    assert all(0 <= p <= 1 for p in adjusted)
