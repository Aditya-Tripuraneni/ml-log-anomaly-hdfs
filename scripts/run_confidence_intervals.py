"""Bootstrap 95% confidence intervals for F1 and PR-AUC of every model on the test split.

Usage: uv run python scripts/run_confidence_intervals.py [--n-boot 1000] [--quick]

Steps: load sessions -> split -> count vectors (vocabulary from train only) -> retrain
logistic regression, XGBoost and Isolation Forest with the hyperparameters already chosen
(read from their metrics JSON) -> pick each F1 cutoff on validation -> score test once and
save it to results/scores/<model>.npz. The LSTM's test scores are read from
results/scores/deeplog_lstm.npz (written by run_deeplog_lstm.py) and skipped if missing.

Then bootstrap the test sessions with each cutoff held fixed: one interval per model, plus a
paired interval of (supervised - unsupervised) for every pair. Writes
results/metrics/confidence_intervals.json. --quick uses 50 resamples for a smoke test.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hdfs_log_anomaly.bootstrap import SEED, bootstrap_ci, paired_diff_ci
from hdfs_log_anomaly.data import load_sessions, make_splits
from hdfs_log_anomaly.evaluation import best_f1_threshold
from hdfs_log_anomaly.features import EventCountVectorizer
from hdfs_log_anomaly.models import isolation_forest as iforest
from hdfs_log_anomaly.models import logistic_regression as lr
from hdfs_log_anomaly.models import xgboost_model as xgb

RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = RESULTS / "metrics"
SCORES = RESULTS / "scores"
OUTPUT = METRICS / "confidence_intervals.json"
SUPERVISED = ("logistic_regression", "xgboost")
UNSUPERVISED = ("isolation_forest", "deeplog_lstm")


def save_scores(name, block_id, label, score, threshold) -> None:
    """Write one model's test predictions in the shared score-file format."""
    np.savez_compressed(  # compressed: these files are committed for the McNemar tests
        SCORES / f"{name}.npz",
        block_id=np.asarray(block_id, dtype=str),
        label=np.asarray(label, dtype=np.int8),
        score=np.asarray(score, dtype=np.float64),
        threshold=np.float64(threshold),
        model=name,
    )


def load_lstm(test_block_id: np.ndarray) -> dict | None:
    """Return the LSTM's test scores and cutoff, or None if its score file is missing."""
    path = SCORES / "deeplog_lstm.npz"
    if not path.exists():
        print(f"skipping deeplog_lstm: {path} not found (run scripts/run_deeplog_lstm.py)")
        return None
    saved = np.load(path)
    if not np.array_equal(saved["block_id"], test_block_id):
        raise ValueError(f"{path} block_ids do not match the test split in order")
    return {"score": saved["score"], "threshold": float(saved["threshold"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="50 resamples (smoke test)")
    args = parser.parse_args()
    n_boot = 50 if args.quick else args.n_boot

    train, val, test = make_splits(load_sessions())
    vectorizer = EventCountVectorizer().fit(train)
    X_train, X_val, X_test = (vectorizer.transform(df) for df in (train, val, test))
    y_train, y_val, y_test = (df.label.to_numpy() for df in (train, val, test))
    test_block_id = test.block_id.to_numpy(dtype=str)

    chosen_C = json.loads((METRICS / "logistic_regression.json").read_text())["chosen_C"]
    xgb_params = json.loads((METRICS / "xgboost.json").read_text())["chosen"]
    if_metrics = json.loads((METRICS / "isolation_forest.json").read_text())
    if_params = if_metrics.get(
        "chosen",
        {
            "n_estimators": iforest.N_ESTIMATORS,
            "max_samples": iforest.MAX_SAMPLES,
            "max_features": iforest.MAX_FEATURES,
        },
    )
    fitted = {
        "logistic_regression": (lr, lr.train(X_train, y_train, C=chosen_C)),
        "xgboost": (xgb, xgb.train(X_train, y_train, **xgb_params)),
        # unsupervised: features only; hyperparameters from isolation_forest.json
        "isolation_forest": (iforest, iforest.train(X_train, **if_params)),
    }

    # Test scores and the validation-chosen cutoff for every model.
    SCORES.mkdir(parents=True, exist_ok=True)
    models = {}
    for name, (module, model) in fitted.items():
        threshold = best_f1_threshold(y_val, module.scores(model, X_val))
        score = module.scores(model, X_test)
        save_scores(name, test_block_id, y_test, score, threshold)
        models[name] = {"score": score, "threshold": threshold}
    lstm = load_lstm(test_block_id)
    if lstm is not None:
        models["deeplog_lstm"] = lstm

    per_model = {
        name: bootstrap_ci(y_test, m["score"], m["threshold"], n_boot=n_boot, seed=SEED)
        for name, m in models.items()
    }
    paired = {
        f"{a} - {b}": paired_diff_ci(
            y_test,
            models[a]["score"], models[a]["threshold"],
            models[b]["score"], models[b]["threshold"],
            n_boot=n_boot, seed=SEED,
        )
        for a in SUPERVISED
        for b in UNSUPERVISED
        if b in models
    }

    out = {
        "seed": SEED,
        "n_boot": n_boot,
        "n_test": len(test),
        "alpha": 0.05,
        "resampling": "stratified by label, thresholds fixed from validation",
        "models": per_model,
        "paired_differences": paired,
    }
    OUTPUT.write_text(json.dumps(out, indent=2))

    print(f"\n{n_boot} stratified bootstrap resamples of {len(test)} test sessions (95% CI)")
    tables = (("model", per_model, ".4f"), ("supervised - unsupervised", paired, "+.4f"))
    for title, table, fmt in tables:
        print(f"\n{title:40s} {'F1':^26s} {'PR-AUC':^26s}")
        for name, ci in table.items():
            cells = (
                f"{ci[m]['point']:{fmt}} [{ci[m]['low']:{fmt}}, {ci[m]['high']:{fmt}}]"
                for m in ("f1", "pr_auc")
            )
            print(f"{name:40s} " + " ".join(f"{c:26s}" for c in cells))
    print(f"\nsaved {OUTPUT}")


if __name__ == "__main__":
    main()
