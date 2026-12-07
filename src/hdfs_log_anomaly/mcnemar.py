"""McNemar's test on paired binary predictions, with Holm correction for several pairs.

Compares two models on the same sessions by counting disagreements in correctness
(not class labels). Only sessions where exactly one model is right enter the test.
"""

import numpy as np
from scipy.stats import binomtest


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact two-sided McNemar test of whether model a and model b differ in accuracy.

    Returns the disagreement counts and an exact binomial p-value under the null that
    the two models are equally likely to be the one that is right when they disagree.
    n_a_only = a correct and b wrong; n_b_only = b correct and a wrong.
    """
    y_true = np.asarray(y_true).astype(bool)
    correct_a = np.asarray(pred_a).astype(bool) == y_true
    correct_b = np.asarray(pred_b).astype(bool) == y_true
    n_a_only = int(np.count_nonzero(correct_a & ~correct_b))
    n_b_only = int(np.count_nonzero(~correct_a & correct_b))
    n = n_a_only + n_b_only
    if n == 0:
        p_value = 1.0
    else:
        # Under the null, n_a_only ~ Binomial(n, 0.5). Exact two-sided test.
        p_value = float(binomtest(n_a_only, n, 0.5, alternative="two-sided").pvalue)
    return {
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "n_disagree": n,
        "p_value": p_value,
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values, same order as the input list."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        # Multiply by remaining tests; never decrease as we move down the ranked list.
        running = max(running, p_values[idx] * (m - rank))
        adjusted[idx] = min(running, 1.0)
    return adjusted
