# Task Split

Each person owns their models end to end: script, training, evaluation, and presenting
results at team meetings. Everyone reviews someone else's work.

| Owner | Models / work | Status |
|---|---|---|
| Aditya | Logistic Regression (supervised) | Done: model, script, tests, metrics, confusion matrix |
| Aditya | XGBoost (supervised) | Done: model, script, tests, metrics, confusion matrix |
| Aditya | Shared pipeline (`data.py`, `features.py`, `evaluation.py`, `plots.py`) | Done |
| Aditya | Label-fraction experiment (1% / 10% / 100%) | Done: helper, script, tests, metrics |
| Aditya | 5-fold cross-validation of LR and XGBoost, shared fold helper, wider XGBoost search | Done: `cross_validation.py`, scripts, tests, metrics |
| Vanessa | Isolation Forest (unsupervised) | Done: model, script, tests, metrics, confusion matrix |
| Harmanpreet | DeepLog-style LSTM (unsupervised) | Done: model, script, tests, metrics, confusion matrix. Tuned on the full training split on the McMaster GPU server (18 settings, best: window 20, one layer of size 128) |
| Harmanpreet | 5-fold cross-validation of the LSTM | Done: `run_deeplog_lstm_cv.py`, metrics |
| Harmanpreet | Bootstrap 95% confidence intervals for all four models, shared per-session score files | Done: `bootstrap.py`, `run_confidence_intervals.py`, tests, `results/scores/*.npz` |
| Harmanpreet | Error analysis of all four models | Done: `analyze_errors.py`, metrics, figure, report section |
| Harmanpreet | McMaster GPU run kit | Done: `scripts/mcmaster/`, `docs/mcmaster-gpu.md` |

Teammates: Aditya Tripuraneni, Harmanpreet Singh Sagar, Vanessa Lai.

## Contributions so far

**Aditya Tripuraneni**
- Set up the repository: uv project, `src/` layout, docs, `.gitignore`, CPU-only torch and `xgboost-cpu`.
- Built the shared pipeline: data loading and the stratified 70/10/20 split (`data.py`), count-vector features (`features.py`), metrics and the F1 threshold helper (`evaluation.py`), and the confusion-matrix plot (`plots.py`), with tests.
- Wrote the dataset download script and the dataset primer.
- Implemented and evaluated the Logistic Regression baseline and the XGBoost model.
- Ran the label-fraction experiment, the 5-fold cross-validation of both supervised models (with the shared fold helper `cross_validation.py`) and a wider XGBoost hyperparameter search.
- Wrote the report's Dataset section (source, properties, preprocessing, annotation) and set up its IEEE citations.
- Wrote the report's Related Work, the logistic regression paragraph of Implementation and the issues-encountered paragraph.

**Vanessa Lai**
- Added the LaTeX report template.
- Implemented and evaluated Isolation Forest: model, run script, tests, metrics and confusion matrix.
- Wrote the report's Introduction, the Train/Validation/Test Splits subsection, the Isolation Forest paragraph of Implementation, the TA Feedback subsection and the future plans.
- Set up the report build: LaTeX build-file ignores in `.gitignore`, the compiled report PDF, and the Isolation Forest reference in the bibliography.

**Harmanpreet Singh Sagar**
- Implemented and evaluated the DeepLog-style LSTM: model, run script, tests, metrics and confusion matrix, plus `features.event_sequences`.
- Added the top-k ablation of DeepLog's original rule next to the probability-based score, and the DeepLog and PR-AUC references in the bibliography.
- Made the LSTM configurable and GPU-ready, tuned it on the full training split (`tune_deeplog_lstm.py`) and ran its 5-fold cross-validation (`run_deeplog_lstm_cv.py`).
- Set up the unattended GPU pipeline for the McMaster server (`scripts/mcmaster/`, `docs/mcmaster-gpu.md`).
- Added stratified bootstrap 95% confidence intervals for F1 and PR-AUC of all four models, with paired supervised vs. unsupervised differences (`bootstrap.py`, `run_confidence_intervals.py`), and the shared per-session score files used for the McNemar tests.
- Wrote the error analysis script and figure (`analyze_errors.py`): errors by session length, exception events and anomaly type, most frequent and most confident errors, overlap between models, and results on unseen count vectors.
- Wrote the report's Features and Results and Evaluation sections (progress report), and for the final report the LSTM parts of Implementation and Results, the LSTM cross-validation, the Confidence Intervals subsection and the Error Analysis section.

**Everyone**
- Reviewed each other's work, cleaned the unused template sections out of the report, added the confusion-matrix figure and filled in Team Contributions.

## Shared work (everyone)

- [x] Download HDFS_v1 and confirm the 575,061 / 16,838 counts
- [x] Sessionization and label join, using Loghub's pre-parsed event traces (we did not run Drain ourselves)
- [x] Shared split and feature code merged to `main` before model work started
- [x] Final comparison table and plots (results table, confusion matrices for all four models, McNemar and confidence-interval tables, error-by-length figure)
- [x] Cross-validation of every model (LR, XGBoost, Isolation Forest, LSTM)
- [x] Significance testing (McNemar, Holm-corrected) and bootstrap 95% confidence intervals
- [x] Report sections: Introduction, Related Work, Dataset, Features, all four Implementation paragraphs, Results and Evaluation, Significance Testing, Confidence Intervals, Progress, Error Analysis
- [ ] Team Contributions in the report
- [ ] Final read-through, PDF build and submission (code zip, with a link to the Loghub dataset since the data is over 50 MB)
