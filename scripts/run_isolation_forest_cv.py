"""5-fold cross-validation of Isolation Forest on train + validation.

Usage: uv run python scripts/run_isolation_forest_cv.py

The test split is left untouched. Uses the same stratified folds as the supervised
cross-validation (cv_splits / pooled_sessions). For each fold: fit the count-vector
vocabulary and Isolation Forest on 8/9 of the other folds (features only, no labels),
pick the F1 cutoff on the remaining 1/9, then score the held-out fold once. Uses the
tuned hyperparameters from results/metrics/isolation_forest.json when available
(otherwise the module defaults).

Writes results/metrics/isolation_forest_cv.json with every fold's metrics plus mean and
standard deviation across folds.
"""

import json
from pathlib import Path

import numpy as np

from hdfs_log_anomaly.cross_validation import SEED, cv_splits, pooled_sessions
from hdfs_log_anomaly.evaluation import best_f1_threshold, evaluate
from hdfs_log_anomaly.features import EventCountVectorizer
from hdfs_log_anomaly.models.isolation_forest import (
    MAX_FEATURES,
    MAX_SAMPLES,
    N_ESTIMATORS,
    scores,
    train,
)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "metrics"
OUTPUT = RESULTS / "isolation_forest_cv.json"
N_SPLITS = 5
METRICS = ("precision", "recall", "f1", "pr_auc")


def main() -> None:
    pooled = pooled_sessions()
    y = pooled.label.to_numpy()
    if_metrics_path = RESULTS / "isolation_forest.json"
    if if_metrics_path.exists():
        params = json.loads(if_metrics_path.read_text()).get(
            "chosen",
            {
                "n_estimators": N_ESTIMATORS,
                "max_samples": MAX_SAMPLES,
                "max_features": MAX_FEATURES,
            },
        )
    else:
        params = {
            "n_estimators": N_ESTIMATORS,
            "max_samples": MAX_SAMPLES,
            "max_features": MAX_FEATURES,
        }

    folds = []
    for fold, (fit_idx, threshold_idx, eval_idx) in enumerate(
        cv_splits(y, N_SPLITS), start=1
    ):
        vectorizer = EventCountVectorizer().fit(pooled.iloc[fit_idx])
        X_fit, X_threshold, X_eval = (
            vectorizer.transform(pooled.iloc[idx])
            for idx in (fit_idx, threshold_idx, eval_idx)
        )
        model = train(X_fit, **params)
        cutoff = best_f1_threshold(y[threshold_idx], scores(model, X_threshold))
        eval_scores = scores(model, X_eval)
        metrics = evaluate(
            y[eval_idx], (eval_scores >= cutoff).astype(int), eval_scores
        )
        folds.append({k: float(v) for k, v in metrics.items()} | {"fold": fold})
        print(
            f"fold {fold} isolation_forest   F1 {metrics['f1']:.4f}  "
            f"PR-AUC {metrics['pr_auc']:.4f}"
        )

    summary = {
        metric: {
            "mean": float(np.mean([f[metric] for f in folds])),
            "std": float(np.std([f[metric] for f in folds], ddof=1)),
        }
        for metric in METRICS
    }
    out = {
        "model": "isolation_forest",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "sessions": len(pooled),
        "chosen": params,
        "contamination": "auto",
        "trained_on_labels": False,
        "folds": folds,
        "summary": summary,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2))
    print(
        "isolation_forest",
        {m: f"{s['mean']:.4f} ± {s['std']:.4f}" for m, s in summary.items()},
    )
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
