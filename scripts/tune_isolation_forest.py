"""Grid-search Isolation Forest hyperparameters on validation PR-AUC.

Usage: uv run python scripts/tune_isolation_forest.py

Searches n_estimators x max_samples x max_features (24 configs including the current
defaults). Every configuration is fitted on train features only (no labels) and ranked by
validation PR-AUC. The best one is then F1-thresholded on validation and scored on test.
Writes results/metrics/isolation_forest_tuning.json. To adopt the best settings as the
report model, run scripts/run_isolation_forest.py (same grid via tune()).
"""

import json
from pathlib import Path

from sklearn.metrics import average_precision_score

from hdfs_log_anomaly.data import SEED, load_sessions, make_splits
from hdfs_log_anomaly.evaluation import best_f1_threshold, evaluate
from hdfs_log_anomaly.features import EventCountVectorizer
from hdfs_log_anomaly.models import isolation_forest as iforest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "metrics"
OUTPUT = RESULTS / "isolation_forest_tuning.json"
CURRENT = {
    "n_estimators": iforest.N_ESTIMATORS,
    "max_samples": iforest.MAX_SAMPLES,
    "max_features": iforest.MAX_FEATURES,
}


def test_metrics(model, X_val, y_val, X_test, y_test) -> dict:
    cutoff = best_f1_threshold(y_val, iforest.scores(model, X_val))
    test_scores = iforest.scores(model, X_test)
    metrics = evaluate(y_test, (test_scores >= cutoff).astype(int), test_scores)
    return {k: float(v) for k, v in metrics.items()}


def main() -> None:
    train, val, test = make_splits(load_sessions())
    vectorizer = EventCountVectorizer().fit(train)
    X_train, X_val, X_test = (vectorizer.transform(df) for df in (train, val, test))
    y_val, y_test = val.label.to_numpy(), test.label.to_numpy()

    model, tuning = iforest.tune(X_train, X_val, y_val)
    best = max(tuning, key=lambda row: row["val_pr_auc"])
    current_model = iforest.train(X_train, **CURRENT)
    current_pr = float(average_precision_score(y_val, iforest.scores(current_model, X_val)))

    for i, row in enumerate(sorted(tuning, key=lambda r: -r["val_pr_auc"]), start=1):
        print(
            f"{i:2d}/{len(tuning)} { {k: row[k] for k in CURRENT} } "
            f"val PR-AUC {row['val_pr_auc']:.5f}",
            flush=True,
        )

    out = {
        "seed": SEED,
        "n_configs": len(tuning),
        "grid": [
            {"n_estimators": c["n_estimators"], "max_samples": c["max_samples"], "max_features": c["max_features"]}
            for c in iforest.GRID
        ],
        "current_config": CURRENT | {"val_pr_auc": current_pr},
        "current_test": test_metrics(current_model, X_val, y_val, X_test, y_test),
        "best_config": best,
        "best_test": test_metrics(model, X_val, y_val, X_test, y_test),
        "tuning": sorted(tuning, key=lambda r: -r["val_pr_auc"]),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2))
    print("current:", out["current_config"], out["current_test"])
    print("best:   ", out["best_config"], out["best_test"])
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
