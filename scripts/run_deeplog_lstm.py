"""Run the DeepLog-style LSTM end to end and save its metrics.

Usage: uv run python scripts/run_deeplog_lstm.py [--params PATH] [--quick]

  --params PATH  train with the "best" hyperparameters from a tuning JSON (e.g.
                 results/metrics/deeplog_lstm_tuning.json) on the full training split.
  --quick        smoke test: 2,000 sessions, 1 epoch. Results are not meaningful.

Without flags it uses the module defaults on a 50,000-session subset.

Steps: load sessions -> split -> ordered event sequences -> train the next-event LSTM on a
random subset of train sessions (no labels) -> score every session by its most surprising
next token (-log P, end-of-session included) -> pick the F1 cutoff on validation -> apply
once to test. The original DeepLog top-k rule is scored the same way as an ablation.
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np

from hdfs_log_anomaly.data import SEED, SPLIT, load_sessions, make_splits
from hdfs_log_anomaly.evaluation import best_f1_threshold, evaluate
from hdfs_log_anomaly.features import event_sequences
from hdfs_log_anomaly.models import deeplog_lstm as dl
from hdfs_log_anomaly.plots import plot_confusion_matrix

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "metrics" / "deeplog_lstm.json"
FIGURES = RESULTS / "figures"
SCORES = RESULTS / "scores" / "deeplog_lstm.npz"


def load_params(path: Path) -> dict:
    """The "best" hyperparameters from a tuning JSON, keeping only keys train() accepts."""
    best = json.loads(path.read_text())["best"]
    accepted = inspect.signature(dl.train).parameters
    return {k: v for k, v in best.items() if k in accepted and k != "sequences"}


def save_scores(test, test_scores: np.ndarray, threshold: float) -> None:
    """Shared per-session test score file; predict anomaly when score >= threshold."""
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(  # compressed: the file is committed for the McNemar tests
        SCORES,
        block_id=test.block_id.to_numpy().astype(str),
        label=test.label.to_numpy().astype(np.int8),
        score=test_scores.astype(np.float64),
        threshold=np.float64(threshold),
        model="deeplog_lstm",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, help="tuning JSON with a 'best' dict")
    parser.add_argument("--quick", action="store_true", help="2,000 sessions, 1 epoch")
    args = parser.parse_args()

    if args.params:
        params, source = {**load_params(args.params), "n_sessions": None}, str(args.params)
    else:
        params, source = {}, "module defaults"
    if args.quick:
        params.update(n_sessions=2_000, epochs=1)
        source += " (--quick)"

    train_df, val, test = make_splits(load_sessions())
    y_val, y_test = val.label.to_numpy(), test.label.to_numpy()

    train_seqs = event_sequences(train_df)
    n_sessions = params.get("n_sessions", dl.TRAIN_SESSIONS)
    sessions_used = len(train_seqs) if n_sessions is None else min(n_sessions, len(train_seqs))

    started = time.perf_counter()
    model = dl.train(train_seqs, **params, verbose=True)
    train_seconds = time.perf_counter() - started

    val_seqs, test_seqs = event_sequences(val), event_sequences(test)

    def run(method: str):
        val_scores = dl.scores(model, val_seqs, method)
        test_scores = dl.scores(model, test_seqs, method)
        threshold = best_f1_threshold(y_val, val_scores)
        metrics = {
            split: {k: float(v) for k, v in evaluate(y, (s >= threshold).astype(int), s).items()}
            for split, y, s in (("val", y_val, val_scores), ("test", y_test, test_scores))
        }
        return threshold, metrics, test_scores

    threshold, metrics, test_scores = run("nll")
    topk_threshold, topk_metrics, _ = run("rank")

    results = {
        "model": "deeplog_lstm",
        "seed": SEED,
        "split": SPLIT,
        "split_sizes": {"train": len(train_df), "val": len(val), "test": len(test)},
        "train_sessions_used": sessions_used,
        "trained_on_labels": False,
        "params_source": source,
        "device": str(model.device),
        "hyperparameters": {
            **model.params,
            "loss": "cross-entropy (next event)",
            "optimizer": "Adam",
        },
        "event_types_seen_in_training": model.n_events,
        "train_loss_per_epoch": model.train_losses,
        "train_seconds": round(train_seconds, 1),
        "score": "max -log P(next token) over the session, end-of-session token included",
        "f1_threshold_from_val": threshold,
        "metrics": metrics,
        "ablation_topk_rank": {
            "score": "worst rank of a true next token (original DeepLog top-k rule)",
            "top_k_from_val": int(topk_threshold),
            "metrics": topk_metrics,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2))
    save_scores(test, test_scores, threshold)

    plot_confusion_matrix(
        y_test, (test_scores >= threshold).astype(int),
        "DeepLog LSTM: confusion matrix (test set)",
        FIGURES / "deeplog_lstm_confusion_matrix.png",
    )

    print(f"threshold = {threshold:.4f} (flag if some next token has P < {2.718**-threshold:.4f})")
    for split, values in metrics.items():
        print(f"{split:>4}: " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()))
    print(f"ablation, top-k rule (k = {int(topk_threshold)}):")
    for split, values in topk_metrics.items():
        print(f"{split:>4}: " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()))
    print(f"saved {OUTPUT} and {SCORES}")


if __name__ == "__main__":
    main()
