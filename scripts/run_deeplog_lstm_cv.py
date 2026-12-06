"""5-fold cross-validation of the DeepLog-style LSTM on train + validation.

Usage: uv run python scripts/run_deeplog_lstm_cv.py [--quick]

  --quick  smoke test: 2,000 training sessions, 1 epoch, first 2 folds only. Writes
           results/metrics/deeplog_lstm_cv_quick.json. Results are not meaningful.

The test split is left untouched. Uses the same stratified folds as the other
cross-validation scripts (cv_splits / pooled_sessions). For each fold: train the LSTM on
every fit session (event order only, no labels), pick the F1 cutoff on the threshold part,
then score the held-out fold once. Hyperparameters are the "best" ones from
results/metrics/deeplog_lstm_tuning.json; if that file is missing, the module defaults.

Writes results/metrics/deeplog_lstm_cv.json after every fold, and on a restart skips the
folds already saved, so an interruption loses at most one fold. Mean and standard
deviation across folds are added once all folds are done.
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np

from hdfs_log_anomaly.cross_validation import SEED, cv_splits, pooled_sessions
from hdfs_log_anomaly.evaluation import best_f1_threshold, evaluate
from hdfs_log_anomaly.features import event_sequences
from hdfs_log_anomaly.models import deeplog_lstm as dl

RESULTS = Path(__file__).resolve().parents[1] / "results" / "metrics"
TUNING = RESULTS / "deeplog_lstm_tuning.json"
N_SPLITS = 5
METRICS = ("precision", "recall", "f1", "pr_auc")


def load_params() -> tuple[dict, str]:
    """train() kwargs and where they came from: the tuned values over the module defaults,
    so the saved JSON always lists every hyperparameter used."""
    defaults = {
        name: p.default
        for name, p in inspect.signature(dl.train).parameters.items()
        if name not in ("sequences", "device", "verbose")
    }
    if not TUNING.exists():
        print(f"WARNING: {TUNING} not found, using the module defaults")
        return defaults, "module defaults"
    best = json.loads(TUNING.read_text())["best"]
    return defaults | {k: v for k, v in best.items() if k in defaults}, str(TUNING)


def save(out: dict, path: Path) -> None:
    """Write to a temp file first, so an interrupted write never corrupts saved folds."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="2,000 sessions, 1 epoch, 2 folds"
    )
    args = parser.parse_args()

    params, source = load_params()
    params["n_sessions"] = None  # train on every fit session
    n_folds = N_SPLITS
    output = RESULTS / "deeplog_lstm_cv.json"
    if args.quick:
        params.update(n_sessions=2_000, epochs=1)
        source += " (--quick)"
        n_folds = 2
        output = RESULTS / "deeplog_lstm_cv_quick.json"

    pooled = pooled_sessions()
    y = pooled.label.to_numpy()

    # Folds are seeded, so a restart regenerates the same splits and saved folds stay valid.
    # Only resume if the saved run used the same hyperparameters.
    folds = []
    if output.exists():
        saved = json.loads(output.read_text())
        if saved.get("hyperparameters") == params:
            folds = saved["folds"]
            print(f"resuming: folds {[f['fold'] for f in folds]} already in {output}")
        else:
            print(f"{output} used other hyperparameters, starting over")

    out = {
        "model": "deeplog_lstm",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "sessions": len(pooled),
        "trained_on_labels": False,
        "params_source": source,
        "device": str(dl.pick_device()),
        "hyperparameters": params,
        "score": "max -log P(next token) over the session, end-of-session token included",
        "folds": folds,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)

    done = {f["fold"] for f in folds}
    for fold, (fit_idx, threshold_idx, eval_idx) in enumerate(
        cv_splits(y, N_SPLITS), start=1
    ):
        if fold > n_folds:
            break
        if fold in done:
            continue
        fit_seqs, threshold_seqs, eval_seqs = (
            event_sequences(pooled.iloc[idx])
            for idx in (fit_idx, threshold_idx, eval_idx)
        )
        started = time.perf_counter()
        model = dl.train(fit_seqs, **params, verbose=True)
        train_seconds = time.perf_counter() - started

        cutoff = best_f1_threshold(y[threshold_idx], dl.scores(model, threshold_seqs))
        eval_scores = dl.scores(model, eval_seqs)
        metrics = evaluate(
            y[eval_idx], (eval_scores >= cutoff).astype(int), eval_scores
        )
        folds.append(
            {k: float(v) for k, v in metrics.items()}
            | {"fold": fold, "train_seconds": round(train_seconds, 1)}
        )
        folds.sort(key=lambda f: f["fold"])
        save(out, output)
        print(
            f"fold {fold} deeplog_lstm   F1 {metrics['f1']:.4f}  "
            f"PR-AUC {metrics['pr_auc']:.4f}  ({train_seconds:.0f}s training)"
        )

    if len(folds) == n_folds:
        out["summary"] = {
            metric: {
                "mean": float(np.mean([f[metric] for f in folds])),
                "std": float(np.std([f[metric] for f in folds], ddof=1)),
            }
            for metric in METRICS
        }
        save(out, output)
        print(
            "deeplog_lstm",
            {m: f"{s['mean']:.4f} ± {s['std']:.4f}" for m, s in out["summary"].items()},
        )
    print(f"saved {output}")


if __name__ == "__main__":
    main()
