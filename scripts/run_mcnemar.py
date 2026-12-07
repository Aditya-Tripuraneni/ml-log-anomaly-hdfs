"""McNemar's tests: each unsupervised model vs each supervised model on the test set.

Usage: uv run python scripts/run_mcnemar.py

Reads results/scores/<model>.npz (written by run_confidence_intervals.py /
run_deeplog_lstm.py). Predictions are score >= threshold. No retraining. Writes
results/metrics/mcnemar.json with disagreement counts, exact p-values, and
Holm-corrected p-values across the four pairs.
"""

import json
from pathlib import Path

import numpy as np

from hdfs_log_anomaly.mcnemar import holm, mcnemar

RESULTS = Path(__file__).resolve().parents[1] / "results"
SCORES = RESULTS / "scores"
OUTPUT = RESULTS / "metrics" / "mcnemar.json"
SUPERVISED = ("logistic_regression", "xgboost")
UNSUPERVISED = ("isolation_forest", "deeplog_lstm")


def load_pred(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (block_id, label, pred) for one model. pred is True = anomalous."""
    path = SCORES / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; run scripts/run_confidence_intervals.py "
            f"(and scripts/run_deeplog_lstm.py for the LSTM) first"
        )
    data = np.load(path, allow_pickle=False)
    return data["block_id"], data["label"], data["score"] >= data["threshold"]


def main() -> None:
    loaded = {name: load_pred(name) for name in (*SUPERVISED, *UNSUPERVISED)}
    ref_id, ref_label, _ = loaded[SUPERVISED[0]]
    for name, (block_id, label, _) in loaded.items():
        if not np.array_equal(block_id, ref_id):
            raise ValueError(f"{name}.npz block_id order does not match {SUPERVISED[0]}")
        if not np.array_equal(label, ref_label):
            raise ValueError(f"{name}.npz labels do not match {SUPERVISED[0]}")

    pairs = []
    for supervised in SUPERVISED:
        for unsupervised in UNSUPERVISED:
            _, _, pred_a = loaded[supervised]
            _, _, pred_b = loaded[unsupervised]
            # a = supervised, b = unsupervised: n_a_only = supervised correct, unsupervised wrong.
            result = mcnemar(ref_label, pred_a, pred_b)
            pairs.append(
                {
                    "supervised": supervised,
                    "unsupervised": unsupervised,
                    **result,
                }
            )

    adjusted = holm([row["p_value"] for row in pairs])
    for row, p_adj in zip(pairs, adjusted):
        row["p_value_holm"] = float(p_adj)
        row["significant_holm_0.05"] = bool(p_adj < 0.05)

    out = {
        "n_test": int(len(ref_label)),
        "alpha": 0.05,
        "correction": "Holm–Bonferroni over the four supervised vs unsupervised pairs",
        "note": (
            "n_a_only = supervised correct and unsupervised wrong; "
            "n_b_only = unsupervised correct and supervised wrong"
        ),
        "pairs": pairs,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2))

    print(f"McNemar on {len(ref_label)} test sessions (exact binomial, Holm-corrected)")
    print(
        f"{'supervised':20s} {'unsupervised':18s} "
        f"{'a_only':>7s} {'b_only':>7s} {'p':>10s} {'p_holm':>10s}"
    )
    for row in pairs:
        print(
            f"{row['supervised']:20s} {row['unsupervised']:18s} "
            f"{row['n_a_only']:7d} {row['n_b_only']:7d} "
            f"{row['p_value']:10.2e} {row['p_value_holm']:10.2e}"
            + (" *" if row["significant_holm_0.05"] else "")
        )
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
