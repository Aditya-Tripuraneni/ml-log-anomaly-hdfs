"""Grid search for the DeepLog-style LSTM, ranked on the validation split.

Usage: uv run python scripts/tune_deeplog_lstm.py [--quick]

  --quick  smoke test: 2 configs, 2,000 sessions, 1 epoch, written to
           results/metrics/deeplog_lstm_tuning_quick.json. Results are not meaningful.

Grid: window x hidden_size x num_layers (18 configs); epochs and learning rate stay at the
module defaults. Every config trains on the full training split (no labels) and is scored
on the validation split only; the test split is never touched here. The best config is the
one with the highest validation PR-AUC (the same rule used to pick C for logistic
regression). F1 at the validation-optimal cutoff is recorded for reference.

Writes results/metrics/deeplog_lstm_tuning.json after every config, so the run can be
resumed: finished configs are skipped on restart. scripts/run_deeplog_lstm.py --params reads
its "best" dict.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

from sklearn.metrics import average_precision_score, f1_score

from hdfs_log_anomaly.data import SEED, load_sessions, make_splits
from hdfs_log_anomaly.evaluation import best_f1_threshold
from hdfs_log_anomaly.features import event_sequences
from hdfs_log_anomaly.models import deeplog_lstm as dl

METRICS = Path(__file__).resolve().parents[1] / "results" / "metrics"
GRID = {"window": [5, 10, 20], "hidden_size": [32, 64, 128], "num_layers": [1, 2]}
QUICK_GRID = {"window": [5, 10], "hidden_size": [32], "num_layers": [1]}


def config_key(row: dict) -> tuple:
    return tuple(row[name] for name in GRID)


def best_config(results: list[dict], fixed: dict) -> dict:
    """Highest validation PR-AUC. Holds only train() arguments, so run_deeplog_lstm.py
    --params can pass it straight on."""
    top = max(results, key=lambda r: r["val_pr_auc"])
    return {name: top[name] for name in GRID} | fixed


def save(path: Path, out: dict) -> None:
    """Write to a temp file, then swap it in, so a crash mid-write can't corrupt the JSON."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="2 configs, 2,000 sessions, 1 epoch")
    args = parser.parse_args()

    grid = QUICK_GRID if args.quick else GRID
    n_sessions = 2_000 if args.quick else None  # None = full training split
    fixed = {"epochs": 1 if args.quick else dl.EPOCHS, "learning_rate": dl.LEARNING_RATE}
    output = METRICS / ("deeplog_lstm_tuning_quick.json" if args.quick else "deeplog_lstm_tuning.json")

    # Sequences are the same for every config, so build them once.
    train_df, val, _ = make_splits(load_sessions())
    train_seqs, val_seqs = event_sequences(train_df), event_sequences(val)
    y_val = val.label.to_numpy()
    train_sessions = len(train_seqs) if n_sessions is None else min(n_sessions, len(train_seqs))

    out = {
        "seed": SEED,
        "grid": grid,
        "fixed": fixed,
        "train_sessions": train_sessions,
        "selection": "highest validation PR-AUC",
        "results": [],
        "best": None,
    }
    if output.exists():
        previous = json.loads(output.read_text())
        # Only resume a run made with the same settings, otherwise results would mix.
        if previous["fixed"] != fixed or previous["train_sessions"] != train_sessions:
            raise SystemExit(f"{output} was made with different settings; move it away first")
        out["results"] = previous["results"]
        out["best"] = best_config(out["results"], fixed) if out["results"] else None
    done = {config_key(row) for row in out["results"]}

    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    for i, config in enumerate(configs, start=1):
        if config_key(config) in done:
            print(f"{i:2d}/{len(configs)} {config} already done, skipping")
            continue

        started = time.perf_counter()
        model = dl.train(train_seqs, n_sessions=n_sessions, **fixed, **config)
        train_seconds = time.perf_counter() - started

        val_scores = dl.scores(model, val_seqs)
        threshold = best_f1_threshold(y_val, val_scores)
        row = {
            **config,
            "val_pr_auc": float(average_precision_score(y_val, val_scores)),
            "val_f1": float(f1_score(y_val, (val_scores >= threshold).astype(int))),
            "threshold": threshold,
            "final_train_loss": model.train_losses[-1],
            "train_seconds": round(train_seconds, 1),
            "device": str(model.device),
        }
        out["results"].append(row)

        out["best"] = best_config(out["results"], fixed)
        save(output, out)
        print(
            f"{i:2d}/{len(configs)} {config} val PR-AUC {row['val_pr_auc']:.5f} "
            f"F1 {row['val_f1']:.4f} ({train_seconds:.0f}s on {row['device']})",
            flush=True,
        )

    print(f"best: {out['best']}")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
