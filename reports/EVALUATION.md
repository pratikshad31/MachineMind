# Evaluation results

All numbers below were measured by the scripts in this repository. Data is synthetic (AI4I 2020, CC BY 4.0), so none of this demonstrates real-world industrial performance. Sections marked 'not run yet' have no measurement.

## 1. Data split

| split | rows | failures | failure rate |
|---|---|---|---|
| train | 7000 | 237 | 0.0339 |
| val | 1500 | 51 | 0.0340 |
| test | 1500 | 51 | 0.0340 |

## 2. Model comparison (5-fold CV on the training split)

| config | PR-AUC (mean ± std) | ROC-AUC | precision@0.5 | recall@0.5 | train-CV gap |
|---|---|---|---|---|---|
| rf_eng | 0.880 ± 0.047 | 0.973 | 0.958 | 0.764 | 0.120 |
| hgb_eng | 0.867 ± 0.050 | 0.961 | 0.948 | 0.780 | 0.133 |
| rf_eng_smote | 0.830 ± 0.042 | 0.973 | 0.716 | 0.810 | 0.169 |
| tree_eng | 0.773 ± 0.043 | 0.895 | 0.393 | 0.861 | 0.101 |
| hgb_base | 0.759 ± 0.065 | 0.957 | 0.717 | 0.671 | 0.241 |
| rf_base | 0.730 ± 0.038 | 0.960 | 0.823 | 0.498 | 0.269 |
| logreg_eng | 0.478 ± 0.051 | 0.928 | 0.166 | 0.840 | 0.000 |
| tree_base | 0.467 ± 0.022 | 0.832 | 0.267 | 0.806 | 0.218 |
| logreg_eng_smote | 0.463 ± 0.044 | 0.927 | 0.174 | 0.831 | 0.003 |
| logreg_base | 0.443 ± 0.065 | 0.902 | 0.140 | 0.810 | 0.007 |

Ablation (engineered minus base features, PR-AUC):

- hgb: +0.108
- logreg: +0.035
- rf: +0.150
- tree: +0.306

Selected: `rf_eng` (rule: simplest model within one std of the best PR-AUC).

## 3. Chosen model: validation and one-time test evaluation

- Model: rf; calibration adopted: sigmoid
- Threshold 0.0278 (highest precision with recall >= 0.9)
- Validation: PR-AUC 0.878, precision 0.561, recall 0.902, F1 0.692, FN 5 (train PR-AUC 1.000)

Test set (evaluated once):

| metric | value | 95% bootstrap CI |
|---|---|---|
| pr_auc | 0.905 | 0.831 to 0.967 |
| precision | 0.495 | 0.427 to 0.573 |
| recall | 0.882 | 0.784 to 0.961 |

Confusion counts: TP 45, FP 46, FN 6, TN 1403. With so few positives the intervals are wide; very high scores are expected on rule-generated synthetic labels.

## 4. Anomaly detection (Isolation Forest, validation)

- Flagged 45 rows (0.030 of validation); 12 of 51 failures flagged
- Anomaly score vs failure label: PR-AUC 0.223, ROC-AUC 0.855 (unsupervised: modest ranking is expected)

## 5. Retrieval

30 answerable and 6 out-of-scope questions (36 total; top-k=5). Questions and corpus were written by the project author, which may flatter the scores.

| metric | value |
|---|---|
| Precision@5 | 0.529 |
| Recall@5 | 0.917 |
| MRR | 0.850 |
| Configured similarity threshold | 0.400 |

Threshold sensitivity:

| threshold | answerable acceptance | out-of-scope rejection |
|---|---|---|
| 0.200 | 1.000 | 1.000 |
| 0.250 | 1.000 | 1.000 |
| 0.300 | 1.000 | 1.000 |
| 0.350 | 1.000 | 1.000 |
| 0.400 | 1.000 | 1.000 |
| 0.450 | 0.967 | 1.000 |

Answerable questions whose first relevant document ranked below 3: 0

## 6. Whole pipeline (validation rows, template reports)

- 51 failures + 100 sampled non-failures; validation (threshold tuned here: optimistic)
- Routing violations: 0; automated report-check failures: 0
- Investigations triggered for failures: 48/51 (95% CI [0.841, 0.98])
- Investigations triggered for non-failures: 6/100 (95% CI [0.028, 0.125])
- Evidence levels, failures: {'supported': 12, 'limited': 34, 'insufficient': 2, 'none_triggered': 3}; non-failures: {'none_triggered': 94, 'limited': 3, 'supported': 2, 'insufficient': 1}
- Retrieval unavailable: 0; SHAP unavailable: 0; triggered but no sources: 0
- Cold start: resources 0.61 s, first investigation 22.6 s
- Latency per investigation (s): {'median': 0.325, 'p95': 0.761, 'max': 8.61}

Did the report point at the mechanism matching the labelled failure mode? (mapping is the author's assumption; RNF excluded as random)

| mode | rows | investigated | matching hint present |
|---|---|---|---|
| TWF | 5 | 4 | 4 |
| HDF | 24 | 24 | 22 |
| PWF | 10 | 10 | 10 |
| OSF | 12 | 12 | 12 |

## 7. Manual report review (blind)

| criterion | yes | no | blank |
|---|---|---|---|
| claims_supported | 10 | 0 | 0 |
| citations_relevant | 9 | 1 | 0 |
| steps_cautious | 10 | 0 | 0 |
| uncertainty_clear | 10 | 0 | 0 |

10 reports reviewed by the project author.

## 8. API latency and robustness (loopback, single machine)

300 rows per upload; first observed run (not confirmed cold): 0.812 s total investigation.

| step | n | min s | median s | max s |
|---|---|---|---|---|
| upload | 4 | 0.023 | 0.025 | 0.031 |
| predictions | 4 | 0.355 | 0.409 | 0.513 |
| anomalies | 4 | 0.319 | 0.375 | 0.495 |
| analysis | 4 | 0.377 | 0.587 | 0.783 |
| investigation_submit | 4 | 0.017 | 0.02 | 0.026 |
| investigation_total | 4 | 0.701 | 0.824 | 1.188 |
| report_fetch | 4 | 0.007 | 0.007 | 0.01 |
| markdown_fetch | 4 | 0.007 | 0.009 | 0.016 |

Failure injection over HTTP: 12/12 cases returned the expected status.
Concurrency: 3/3 investigations accepted; lifecycle timestamp intervals overlapping: 2; submission-to-started time (s): {'n': 3, 'min': 0.021, 'median': 0.031, 'max': 0.191}; wall time: 2.55 s. Lifecycle overlap does not imply simultaneous pipeline execution; the integration test verifies serialized execution.
Optional local LLM evaluation: not run.

## Limitations of this evaluation

- Synthetic data with rule-generated labels; scores do not transfer to real machines.
- Threshold and agent alert rates were tuned or measured on the validation split: optimistic.
- Small positive counts: read the intervals, not the point values.
- The retrieval set and manual review were produced by a single author.
- Latency was measured on one CPU-only laptop over loopback.
