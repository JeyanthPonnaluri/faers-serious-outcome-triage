# Model card: FAERS serious-outcome triage (LightGBM + isotonic calibration)

**Status: research prototype. Evaluated on a time split. Not for clinical or regulatory decisions.**

## Model details
- **Task:** binary classification. Is a FAERS adverse-event report serious (FDA outcome set: DE, LT, HO, DS, CA, RI, OT)?
- **Model:** LightGBM, tuned with Optuna (25 trials, validation PR-AUC), then isotonic calibration fitted on validation.
- **Features (intake fields only):** `age_years` (unit-converted; null if unknown or outside 0–120), `sex_f`, `sex_m`
  (both 0 when sex is unknown), `n_drugs`, `n_suspect`, `n_primary_suspect`, `n_reactions`.
- **Excluded on purpose:** outcome codes (they define the label); report type `rept_cod` (it restates the label).
- **Reference model:** logistic regression (same features, same calibration).
- **Version:** `model_version` in the API response (hash of `lightgbm.txt`).

## Intended use
- Research into where intake information predicts seriousness, and where it fails.
- Retrospective analysis of review-queue ordering, only with prospective evaluation and human review.

## Out-of-scope use
- Any patient-level clinical or regulatory decision.
- Deciding whether a case is reported, escalated or closed without a trained reviewer.
- Deployment without recalibration on each new quarter and monitoring (below).

## Training and evaluation data
- FAERS 2025 Q1–Q4 (ASCII). 1,465,808 cases after deduplication and deletions.
- **Time split:** train 25Q1–Q2 (668,993); validation 25Q3 (411,527); test 25Q4 (385,288). Test used once.
- Positive rate by quarter: 54.0%, 55.1%, 57.6%, 56.7%.

## Evaluation (test = 25Q4)

| | LightGBM | Logistic regression |
|---|---|---|
| ROC-AUC | 0.723 (95% CI 0.722–0.725) | 0.691 |
| PR-AUC (calibrated) | 0.773 | 0.743 |
| ECE / Brier (calibrated) | 0.018 / 0.209 | 0.026 / 0.219 |
| At 0.90 recall target: recall / precision / flagged | 0.915 / 0.622 / 83.4% | 0.898 / 0.616 / 82.7% |

Flagging every report: recall 1.00, precision 0.567, flagged 100%.

**Interpretation:** a modest ranking signal (ROC-AUC 0.72), and a small triage gain (about 17 points fewer reports flagged,
at 91% recall). The model is not a reliable filter on its own.

## Slices (test, LightGBM at recall-target threshold)
- **Sex:** recall 0.95 for `F`, 0.98 for `M`, **0.65 for unknown** (21% of test reports). Largest gap found; not yet explained.
- **Age:** recall 0.75 for under-18s (n = 17,702) vs 0.97 for 18–64 and 0.99 for 65+. Unknown age (38%): recall 0.80.
- **Reporter occupation:** precision 0.50 for consumers vs 0.80 for physicians.
- Slice gaps reflect base-rate differences as well as model behaviour. They are not causal findings.

## Feature review
Single-quarter ablation (fixed hyperparameters): removing `n_reactions` lowers ROC-AUC from 0.708 to 0.688. Adding report type
raises it to 0.964, which is a label leak, not a better model. Report type is therefore excluded. Repeat the ablation on the time split.

## Calibration and thresholds
- Calibration **degrades on the later quarter** (ECE 0.018, against 0.005 on a single-quarter random split). Probabilities drift
  between quarters, so recalibrate on each new quarter before using them as risk estimates.
- Recall target is chosen on raw validation scores, because isotonic output has few distinct values.
- Cost rule (10:1) flags 99.98% of reports under this label. It is not a usable operating point.
- Validation recall at the chosen threshold is 0.913, not 0.90, because a block of tied scores straddles the threshold.

## Known limitations
1. **One test quarter.** Confidence intervals cover sampling noise only, not drift between quarters.
2. **Sex unknown for about 20% of reports** and recall is much lower for that group. Cause not established.
3. **Label** depends on the definition of serious. OT is in the positive class, and the positive rate rises over the four quarters.
4. **Q1 deletions** are not applied (no `DELETE25Q1.txt` in the project).
5. Logistic regression was not tuned, so it is a reference point, not a fair competitor.
6. Calibration and thresholds were fitted on validation, so validation numbers are optimistic.
7. Final model trained on train only, not refitted on train + validation.
8. Reports are voluntary and under-reported. Rates reflect reporting behaviour, not incidence.

## Ethics and fairness
- Under-18s and cases with unknown sex show lower recall at the same threshold. Both must be reviewed with clinical and
  regulatory experts before any use.
- A model trained on reporting patterns can learn who reports, not only what happens to patients. Reporter-occupation and
  report-type patterns show this.

## Monitoring plan (required before any use)
- Each new quarter: re-score as a time split; track prevalence, feature distributions (PSI), calibration (ECE), and recall at the fixed threshold.
- Recalibrate on the latest validation quarter before any probability is reported.
- Alert if any slice's recall moves more than 5 points from its validation value, or if the unknown-sex group grows.
- Retrain only after human review.

## Regulatory note
Not a medical device. Not evaluated under any medical-device or pharmacovigilance regulation. Any use in a regulated workflow needs its own validation and governance.
