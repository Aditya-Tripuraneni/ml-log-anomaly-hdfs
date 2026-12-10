"""Error analysis of all four models on the test split, from the shared score files.

Usage: uv run python scripts/analyze_errors.py

Reads results/scores/<model>.npz (test scores and the validation-chosen threshold) and
joins them back to each test session's event sequence. No model is retrained. Writes
results/metrics/error_analysis.json with, per model:
  - missed anomalies (FN) and false alarms (FP) by session length
  - how many errors contain an exception-type event (template mentions an exception,
    failure, error, interruption or timeout)
  - recall per Loghub anomaly type code (the Type column, used here only for analysis;
    it is never a model input because it would leak the label)
  - the most common error patterns and the most confident errors, as event sequences
  - results on test sessions whose count vector never appears in training
plus how the errors of the different models overlap. Also draws
results/figures/errors_by_length.png for the two unsupervised models (the supervised
models make too few errors to show on the same scale).
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from hdfs_log_anomaly.data import PREPROCESSED_DIR, load_sessions, make_splits
from hdfs_log_anomaly.features import EventCountVectorizer
from hdfs_log_anomaly.plots import INK, INK_SECONDARY, SURFACE

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "metrics" / "error_analysis.json"
FIGURE = RESULTS / "figures" / "errors_by_length.png"
# Two categorical colours that stay distinguishable under colour blindness; every bar is
# also labelled with its value, so colour is never the only cue.
SERIES = {"isolation_forest": ("Isolation Forest", "#257de0"),
          "deeplog_lstm": ("DeepLog LSTM", "#f47230")}
MODELS = ("logistic_regression", "xgboost", "isolation_forest", "deeplog_lstm")
LENGTH_BINS = [(1, 5), (6, 15), (16, 20), (21, 30), (31, None)]  # events per session
ERROR_WORDS = re.compile(r"exception|failed|error|interrupted|timed out", re.IGNORECASE)
TOP = 5  # patterns / examples listed per model


def load_predictions(test: pd.DataFrame) -> dict:
    """Each model's test scores and predictions, checked to line up with the test split."""
    preds = {}
    for name in MODELS:
        saved = np.load(RESULTS / "scores" / f"{name}.npz")
        if not np.array_equal(saved["block_id"], test.block_id.to_numpy(dtype=str)):
            raise ValueError(f"{name}.npz is not aligned with the test split")
        preds[name] = {"score": saved["score"], "pred": saved["score"] >= saved["threshold"]}
    return preds


def error_events() -> set[int]:
    """Event IDs whose template describes an exception, failure or timeout."""
    templates = pd.read_csv(PREPROCESSED_DIR / "HDFS.log_templates.csv")
    return {
        int(row.EventId[1:])
        for row in templates.itertuples()
        if ERROR_WORDS.search(row.EventTemplate)
    }


def fmt(events) -> str:
    return "[" + ", ".join(f"E{e}" for e in events) + "]"


def by_length(lengths, mask, base) -> list[dict]:
    """For each length bin: how many sessions of `base` fall in it, and the share in `mask`."""
    rows = []
    for low, high in LENGTH_BINS:
        in_bin = (lengths >= low) & (True if high is None else lengths <= high)
        n = int((base & in_bin).sum())
        k = int((mask & in_bin).sum())
        label = f"{low}+" if high is None else f"{low}–{high}"
        rows.append({"length": label, "sessions": n, "errors": k,
                     "error_rate": k / n if n else None})
    return rows


def common_patterns(events: pd.Series, mask) -> list[dict]:
    """The most frequent exact event sequences among the masked sessions."""
    counts = Counter(tuple(e) for e in events[mask])
    return [{"sequence": fmt(seq), "count": c} for seq, c in counts.most_common(TOP)]


def most_confident(events: pd.Series, score, mask, highest: bool) -> list[dict]:
    """Errors the model was most sure about: highest-scoring false alarms, or the
    lowest-scoring missed anomalies. One example per distinct sequence."""
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(-score[idx] if highest else score[idx], kind="stable")]
    out, seen = [], set()
    for i in idx:
        seq = tuple(events.iloc[i])
        if seq not in seen:
            seen.add(seq)
            out.append({"sequence": fmt(seq), "score": float(score[i])})
        if len(out) == TOP:
            break
    return out


def plot_errors_by_length(per_model: dict, path: Path) -> None:
    """Two stacked panels: share of anomalies missed, and share of normal sessions
    flagged, per session-length bin, for the two unsupervised models side by side."""
    panels = (("fn_by_length", "Anomalies missed (%)"),
              ("fp_by_length", "Normal sessions flagged (%)"))
    fig = Figure(figsize=(3.4, 4.2), facecolor=SURFACE)
    axes = fig.subplots(2, 1, sharex=True)
    width = 0.38
    for ax, (key, ylabel) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for offset, (name, (label, color)) in zip((-width / 2, width / 2), SERIES.items()):
            bins = per_model[name][key]
            rates = [100 * (b["error_rate"] or 0) for b in bins]
            x = np.arange(len(bins)) + offset
            ax.bar(x, rates, width=width - 0.04, color=color, label=label)
            for xi, r, b in zip(x, rates, bins):
                # A bin with no sessions of this class has no rate; say so instead of 0.
                text = "n/a" if not b["sessions"] else f"{r:.0f}" if r >= 1 else f"{r:.1f}"
                ax.text(xi, r, text, ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=8)
        ax.tick_params(colors=INK, labelsize=7, length=0)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.margins(y=0.18)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbcb8")
    labels = [b["length"] for b in per_model["isolation_forest"]["fn_by_length"]]
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_xlabel("Session length (events)", color=INK_SECONDARY, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor=SURFACE)


def main() -> None:
    train, _, test = make_splits(load_sessions())
    preds = load_predictions(test)

    y = test.label.to_numpy() == 1
    events = test.events.reset_index(drop=True)
    lengths = events.map(len).to_numpy()
    bad_events = error_events()
    has_error_event = events.map(lambda e: bool(bad_events.intersection(e))).to_numpy()

    # Anomaly type codes, for analysis only (see module docstring).
    types = pd.read_csv(PREPROCESSED_DIR / "Event_traces.csv", usecols=["BlockId", "Type"])
    anomaly_type = test[["block_id"]].merge(
        types.rename(columns={"BlockId": "block_id"}), on="block_id", how="left"
    ).Type.to_numpy()
    frequent_types = [t for t, n in Counter(anomaly_type[y]).most_common() if n >= 30]

    # Test sessions whose count vector never appears in training (as in analyze_repetition).
    vectorizer = EventCountVectorizer().fit(train)
    seen_vectors = {row.tobytes() for row in vectorizer.transform(train)}
    unseen = np.array([row.tobytes() not in seen_vectors for row in vectorizer.transform(test)])

    per_model = {}
    for name, p in preds.items():
        fn, fp = y & ~p["pred"], ~y & p["pred"]
        per_model[name] = {
            "fn": int(fn.sum()),
            "fp": int(fp.sum()),
            "fn_by_length": by_length(lengths, fn, y),
            "fp_by_length": by_length(lengths, fp, ~y),
            "fn_with_error_event": int((fn & has_error_event).sum()),
            "fp_with_error_event": int((fp & has_error_event).sum()),
            "recall_by_anomaly_type": {
                str(int(t)): {
                    "anomalies": int((y & (anomaly_type == t)).sum()),
                    "recall": float(p["pred"][y & (anomaly_type == t)].mean()),
                }
                for t in frequent_types
            },
            "common_fn": common_patterns(events, fn),
            "common_fp": common_patterns(events, fp),
            "confident_fn": most_confident(events, p["score"], fn, highest=False),
            "confident_fp": most_confident(events, p["score"], fp, highest=True),
            "unseen": {
                "anomalies_caught": int((p["pred"] & y & unseen).sum()),
                "errors": int(((p["pred"] != y) & unseen).sum()),
            },
        }

    # Overlap of missed anomalies and false alarms between models.
    missed = {name: y & ~p["pred"] for name, p in preds.items()}
    alarms = {name: ~y & p["pred"] for name, p in preds.items()}
    iforest, lstm = "isolation_forest", "deeplog_lstm"
    overlap = {
        "fn_both_unsupervised": int((missed[iforest] & missed[lstm]).sum()),
        "fn_only_isolation_forest": int((missed[iforest] & ~missed[lstm]).sum()),
        "fn_only_deeplog_lstm": int((missed[lstm] & ~missed[iforest]).sum()),
        "fp_both_unsupervised": int((alarms[iforest] & alarms[lstm]).sum()),
        "fn_all_four": int(np.logical_and.reduce(list(missed.values())).sum()),
        "fn_both_unsupervised_caught_by_xgboost": int(
            (missed[iforest] & missed[lstm] & preds["xgboost"]["pred"]).sum()
        ),
        "common_fn_both_unsupervised": common_patterns(events, missed[iforest] & missed[lstm]),
    }

    out = {
        "n_test": int(len(y)),
        "n_anomalies": int(y.sum()),
        "anomalies_with_error_event": int((y & has_error_event).sum()),
        "normals_with_error_event": int((~y & has_error_event).sum()),
        "error_event_ids": sorted(bad_events),
        "unseen_sessions": int(unseen.sum()),
        "unseen_anomalies": int((unseen & y).sum()),
        "anomaly_length_bins": by_length(lengths, y, np.ones_like(y)),
        "models": per_model,
        "overlap": overlap,
    }
    OUTPUT.write_text(json.dumps(out, indent=2))
    plot_errors_by_length(per_model, FIGURE)
    print(json.dumps(out, indent=2))
    print(f"saved {OUTPUT} and {FIGURE}")


if __name__ == "__main__":
    main()
