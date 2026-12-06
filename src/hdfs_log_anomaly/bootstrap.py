"""Bootstrap 95% confidence intervals for F1 and PR-AUC on the fixed test split.

Each resample draws test sessions with replacement and recomputes both metrics. Resampling
is stratified (normal and anomalous sessions are drawn separately) so every resample keeps
the test set's ~2.9% anomalies and never ends up with too few positives to score.

A resample is represented as a weight per session (how many times it was drawn). That lets
F1 come straight from weighted counts and PR-AUC from one cumulative sum over sessions
sorted once by score, instead of re-sorting 115k rows for every resample.
"""

import numpy as np

SEED = 42
N_BOOT = 1000
METRICS = ("f1", "pr_auc")


class _Scorer:
    """Pre-sorts one model's test scores so each resample's metrics are cheap to compute."""

    def __init__(self, y_true: np.ndarray, y_score: np.ndarray, threshold: float):
        self.positive = y_true == 1
        self.predicted = y_score >= threshold
        # Highest score first; for tied scores only the last row of the group is a PR point.
        self.order = np.argsort(-y_score, kind="stable")
        sorted_scores = y_score[self.order]
        self.group_ends = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
        self.sorted_positive = self.positive[self.order]

    def metrics(self, weights: np.ndarray) -> tuple[float, float]:
        """Return (F1, PR-AUC) for one resample given its per-session weights."""
        tp = weights[self.positive & self.predicted].sum()
        fp = weights[~self.positive & self.predicted].sum()
        fn = weights[self.positive & ~self.predicted].sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0

        # Weighted average precision, same definition as sklearn's average_precision_score.
        w = weights[self.order]
        tps = np.cumsum(w * self.sorted_positive)[self.group_ends]
        fps = np.cumsum(w * ~self.sorted_positive)[self.group_ends]
        precision = np.divide(tps, tps + fps, out=np.zeros_like(tps), where=tps + fps > 0)
        # Sum of (recall step x precision); divide once at the end so a perfect ranking is exactly 1.
        pr_auc = np.sum(np.diff(tps, prepend=0.0) * precision) / tps[-1]
        return float(f1), float(pr_auc)


def _resample_weights(y_true: np.ndarray, n_boot: int, seed: int):
    """Yield n_boot weight vectors: how often each session is drawn, stratified by class."""
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y_true == label) for label in (0, 1)]
    for _ in range(n_boot):
        weights = np.zeros(len(y_true))
        for idx in classes:
            weights[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
        yield weights


def _summarise(point: tuple[float, float], samples: np.ndarray, alpha: float) -> dict:
    """Turn point values and (n_boot, 2) resampled values into percentile intervals."""
    low, high = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {
        metric: {"point": point[i], "low": float(low[i]), "high": float(high[i])}
        for i, metric in enumerate(METRICS)
    }


def bootstrap_ci(
    y_true, y_score, threshold, n_boot=N_BOOT, seed=SEED, alpha=0.05
) -> dict:
    """Percentile bootstrap CI of F1 and PR-AUC on the anomalous class.

    The threshold stays fixed (it was chosen on validation), so the interval reflects
    test-set sampling noise only, not threshold re-tuning. Returns
    {"f1": {"point", "low", "high"}, "pr_auc": {...}}.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score, dtype=float)
    scorer = _Scorer(y_true, y_score, threshold)
    point = scorer.metrics(np.ones(len(y_true)))
    samples = np.array([scorer.metrics(w) for w in _resample_weights(y_true, n_boot, seed)])
    return _summarise(point, samples, alpha)


def paired_diff_ci(
    y_true,
    score_a,
    threshold_a,
    score_b,
    threshold_b,
    n_boot=N_BOOT,
    seed=SEED,
    alpha=0.05,
) -> dict:
    """Percentile bootstrap CI of (model a - model b) for F1 and PR-AUC.

    Both models are scored on the same resampled sessions each time, so the interval
    accounts for them being evaluated on the same test set. An interval that excludes 0
    means the difference is unlikely to be test-set noise. Same output shape as bootstrap_ci.
    """
    y_true = np.asarray(y_true)
    a = _Scorer(y_true, np.asarray(score_a, dtype=float), threshold_a)
    b = _Scorer(y_true, np.asarray(score_b, dtype=float), threshold_b)
    ones = np.ones(len(y_true))
    point = tuple(np.subtract(a.metrics(ones), b.metrics(ones)).tolist())
    samples = np.array(
        [np.subtract(a.metrics(w), b.metrics(w)) for w in _resample_weights(y_true, n_boot, seed)]
    )
    return _summarise(point, samples, alpha)
