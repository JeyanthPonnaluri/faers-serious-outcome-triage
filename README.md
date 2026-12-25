# FAERS serious-outcome triage

Predict whether a FAERS adverse-event report is serious, using only information available at intake.
Research prototype, not a clinical tool. Headline finding: intake fields give only a small triage gain over
flagging every report, and the signal does not fully hold over time.

## Status

| Phase | State |
|---|---|
| 0. Verified baseline | Done. Earlier results withdrawn (`RETRACTION.md`). |
| 1. Parquet pipeline, quality gates, lineage, deletions | Done. Four quarters (2025 Q1–Q4). |
| 2. Tuned LightGBM, calibration, CIs, slices, SHAP | Done. **Headline result is the time split** (train 25Q1–Q2, validate 25Q3, test 25Q4). |
| 3a. Feature review | Done. Report type rejected (restates the label). `n_reactions` kept pending an intake-timing check. |
| 3b. Scoring API (FastAPI) | Done. Tested; smoke-tested in a clean environment. |
| 3c. Docker image | Written, **not built**: no Docker daemon in the build environment. |
| 3d. CI (GitHub Actions) | Written, **not run on GitHub**. Lint and tests pass locally. |
| 3e. Airflow DAG | Parses on Airflow 3.0.6; build task verified on the real data. Full run including training not executed here. |
| 3f. Model card, data card, product framing | Done (`docs/`). |

## Data

FAERS 2025 Q1–Q4 ASCII releases. Q1 came from the project folder. Q2–Q4 were downloaded from the FDA FIS page.

- **Deletions:** each quarter's `Deleted/DELETE<q>.txt` lists cases removed in that quarter. A deletion removes every
  version of the case in that quarter and earlier. Later versions survive. 3,670 superseded versions were removed.
  No deletion file exists for Q1, so Q1-only deletions are not applied.
- **Dedup:** one row per `caseid`, latest `caseversion` across all quarters.
- **Cases:** 1,465,808 after dedup. 331,662 (Q1), 337,331 (Q2), 411,527 (Q3), 385,288 (Q4), by the quarter of the kept version.
- **Label (FDA set):** serious if any `OUTC_COD` is in `DE, LT, HO, DS, CA, RI, OT`. Cases with no `OUTC` row are
  non-serious. The positive rate **rises over time**: 54.0%, 55.1%, 57.6%, 56.7%.
- **Legacy label** (`DE, LT, HO`) is kept for comparison in Phase 0.

## Results

### Time-based split (headline)

Train: 25Q1–Q2 (668,993). Validation: 25Q3 (411,527). Test: 25Q4 (385,288, positive rate 56.7%). Test was used once.

| | LightGBM | Logistic regression | Flag everything |
|---|---|---|---|
| ROC-AUC | **0.723** (0.722–0.725) | 0.691 | 0.50 |
| PR-AUC (calibrated) | **0.773** | 0.743 | 0.567 |
| ECE / Brier (calibrated) | 0.018 / 0.209 | 0.026 / 0.219 | — |
| **Recall 0.90 target:** recall | 0.915 (0.914–0.916) | 0.898 | 1.00 |
| precision | **0.622** (0.620–0.624) | 0.616 | 0.567 |
| share flagged | **83.4%** | 82.7% | 100% |

Interpretation:
- Ranking holds up better on the later quarter than on the random split of 25Q1 (ROC-AUC 0.72 vs 0.71).
- Calibration **worsens** (ECE 0.018 vs 0.005 on the single-quarter split). Probabilities drift between quarters, so
  recalibrate on each new quarter before using them.
- The triage gain remains small: about 17% fewer reports flagged, at 91% recall.

### Random split within 25Q1 (earlier, for comparison)

Same model family on 25Q1 only, stratified 60/20/20. ROC-AUC 0.708, PR-AUC 0.765, recall 0.927 at 87.7% flagged.
Not time-validated. Kept in `reports/phase2_report_stratified_25Q1.json`.

### Slices (test, LightGBM at the recall-target threshold)

- **Sex:** recall 0.95 for `F` (n = 184,311), 0.98 for `M` (n = 121,907), and **0.65 for unknown sex (n = 79,070, 21% of reports)**.
  This is the largest gap found and the first thing to investigate.
- **Age:** recall 0.75 for under-18s (n = 17,702) vs 0.97 for 18–64 and 0.99 for 65+. Unknown age (38% of test): recall 0.80.
- **Reporter occupation:** precision 0.50 for consumers (`CN`), 0.80 for physicians (`MD`).
- **Report type** is not a model feature (see below). It is 97.6% precision on `EXP` reports, because `EXP` reports
  are almost always serious.

Strongest SHAP features (mean |value|): `n_drugs` 0.39, `n_reactions` 0.27, `age_years` 0.25, `sex_m` 0.17.
The high weight on `sex_m` mostly reflects the unknown-sex pattern above.

### Feature review (single-quarter ablation, fixed hyperparameters)

| Feature set | ROC-AUC | Recall / precision at 0.90 target |
|---|---|---|
| Current | 0.708 | 0.927 / 0.593 |
| Without `n_reactions` | 0.688 | 0.906 / 0.593 |
| Plus report type (`rept_cod`) | **0.964** | 0.902 / **0.962** |

Report type is rejected: expedited (`EXP`) reports are the regulatory category for serious events, so the feature restates the label.
`n_reactions` is kept, pending confirmation that it is recorded at intake. This ablation was run before the time split and
should be repeated on it.

## Protocol

Test data is scored once, after every choice is made on validation.

1. Time split when at least three quarters exist (otherwise a stratified split, labelled as not time-validated).
2. Logistic regression (reference). LightGBM tuned with Optuna (25 trials) on validation PR-AUC.
3. Isotonic calibration fitted on validation.
4. Thresholds chosen on validation: a recall target (on raw scores, because isotonic output has few distinct values) and a
   FN×10 + FP cost rule. The cost rule flags 99.98% of reports under this label, so it is not a usable operating point.
5. Bootstrap 95% CIs (300 resamples), slices, and SHAP on 5,000 test cases.

## Run

```bash
pip install -r requirements.txt
python -m faers_triage.pipeline --raw-dir Datasets --data-dir data --reports-dir reports   # ~50 s, four quarters
python -m faers_triage.modeling --gold data/gold/gold.parquet --config configs/phase2.yaml  # ~45 min with 25 trials
python -m faers_triage.feature_review
pytest -q tests
ruff check faers_triage tests dags

uvicorn faers_triage.api:app --port 8000     # scoring API, needs models/
docker build -t faers-triage .               # needs Docker and models/
```

Airflow: `dags/faers_triage_dag.py` (manual trigger; build data, then train).

## Layout

```
configs/pipeline.yaml, configs/phase2.yaml
faers_triage/
  labels.py, features.py   label and feature definitions
  data.py, baseline.py     Phase 0 (single quarter, pandas)
  pipeline.py              bronze → silver → gold (DuckDB, Parquet, deletions, lineage)
  quality.py               quality gates
  splits.py                time split (3+ quarters) and stratified fallback
  evaluate.py              calibration, thresholds, operating points, bootstrap
  modeling.py              Phase 2 driver
  feature_review.py        feature ablation
  api.py                   scoring API (decision support)
dags/faers_triage_dag.py   Airflow DAG
docs/                      MODEL_CARD.md, DATA_CARD.md, PRODUCT_FRAMING.md
tests/                     41 tests
reports/                   quality_report.json, phase2_report.json, feature_review.json, baseline_metrics*.json
models/                    time-split model (gitignored)
models_stratified_25Q1/    earlier single-quarter model (gitignored)
archive/                   legacy scripts and docs (history only)
RETRACTION.md              earlier results that must not be used
```

`Datasets/`, `data/` and `models*/` are gitignored.

## Limits

- **Q1 deletions not applied** (no `DELETE25Q1.txt` in the project).
- **Only 25Q4 is tested.** One test quarter gives a noisy estimate. Confidence intervals cover sampling noise only, not
  drift between quarters.
- **Sex unknown for about 20% of reports**, with recall 0.65. Unknown is a group of its own, and it is not explained yet.
- **Label** includes `OT` (other serious). The positive rate drifts upward across quarters, which may reflect a reporting change.
- **Calibration drifts.** Recalibrate on each new quarter.
- **Tied scores** limit how exactly recall targets can be hit.
- **Intake timing of `n_reactions`** is not confirmed.
- **`reports/baseline_metrics_gold.json`** was generated from 25Q1 only, before the other quarters were added.
- **Calibration and thresholds** were fitted on validation, so validation numbers are optimistic. Test was used once.

## Next steps

1. Investigate the unknown-sex group: why sex is missing, and whether missingness itself predicts seriousness.
2. Repeat the feature ablation on the time split, including `n_reactions`.
3. Confirm the intake timing of `n_reactions` with the data owner.
4. Add a monitoring job for calibration drift and slice recall.
5. Build the Docker image and run the CI workflow on GitHub.
6. Run the full Airflow DAG end to end.
