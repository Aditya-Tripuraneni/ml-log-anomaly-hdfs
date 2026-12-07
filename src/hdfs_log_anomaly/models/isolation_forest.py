"""Unsupervised: Isolation Forest on log-scaled count vectors.

Labels are never passed to fit(). They are used only later, on the validation split, to
pick hyperparameters (PR-AUC) and an F1 cutoff (see evaluation.best_f1_threshold). Input
is the same (n_sessions, n_events) count matrix from EventCountVectorizer as the
supervised models.

Isolation Forest recursively partitions the feature space. Points that fall into short
paths (easy to isolate) are treated as anomalies. contamination is left at "auto"
because we do not use sklearn's built-in predict() labels; we rank sessions with
scores() and threshold them ourselves.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_SAMPLES = "auto"
MAX_FEATURES = 1.0
# Ranked by validation PR-AUC in tune(); contamination stays "auto" (unused for scores).
GRID = tuple(
    {"n_estimators": n, "max_samples": ms, "max_features": mf}
    for n in (100, 200, 500)
    for ms in ("auto", 256, 512, 1.0)
    for mf in (1.0, 0.5)
)


def train(
    X_train: np.ndarray,
    n_estimators: int = N_ESTIMATORS,
    max_samples=MAX_SAMPLES,
    max_features: float = MAX_FEATURES,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit log1p scaling + Isolation Forest on the training features only (no labels)."""
    model = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p)),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    max_features=max_features,
                    contamination="auto",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return model.fit(X_train)


def scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Return one anomaly score per session. Higher means more anomalous.

    sklearn's IsolationForest.score_samples is an *inlier* score: typical (normal)
    sessions get larger values, and easy-to-isolate (anomalous) sessions get smaller,
    often more negative, values.

    evaluate() and best_f1_threshold() assume the opposite polarity — they flag a
    session as anomalous when score >= cutoff, the same convention as logistic
    regression's P(anomaly). Negating the sklearn scores flips the axis so that
    convention holds:

        sklearn:   high = normal,   low = anomaly
        ours:      high = anomaly,  low = normal

    Do not pass model.predict() (+1 inlier / -1 outlier) into evaluate(); those labels
    use sklearn's own contamination cutoff, not the validation F1 threshold.
    """
    return -model.score_samples(X)


def tune(X_train, X_val, y_val, grid=GRID) -> tuple[Pipeline, list[dict]]:
    """Train one model per grid entry and keep the one with the best validation PR-AUC.

    Labels are used only to score the validation ranking, never to fit. Returns the best
    model and one {"n_estimators", "max_samples", "max_features", "val_pr_auc"} row per
    candidate.
    """
    table, best_model, best_pr_auc = [], None, -1.0
    for config in grid:
        model = train(X_train, **config)
        pr_auc = average_precision_score(y_val, scores(model, X_val))
        # JSON-friendly: keep ints/floats/str as-is (max_samples may be "auto" or 1.0).
        row = {**config, "val_pr_auc": float(pr_auc)}
        table.append(row)
        if pr_auc > best_pr_auc:
            best_model, best_pr_auc = model, pr_auc
    return best_model, table


def chosen_params(model: Pipeline) -> dict:
    """Return the IsolationForest hyperparameters we tune, for metrics JSON."""
    params = model.named_steps["iforest"].get_params()
    return {
        "n_estimators": params["n_estimators"],
        "max_samples": params["max_samples"],
        "max_features": params["max_features"],
    }
