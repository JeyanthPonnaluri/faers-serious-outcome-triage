# Feature ablation on the time split (validation quarter 25Q3 only)

Test quarter (25Q4) was not used. Fixed LightGBM settings (lr 0.05, 63 leaves, early stopping on validation).

| Feature set | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|
| Baseline (7 intake fields) | 0.691 | 0.760 |
| Baseline + reporter occupation (occp_cod, one-hot) | 0.766 | 0.821 |
| Baseline without n_reactions | 0.677 | 0.746 |

## Decision: occupation NOT adopted

Occupation is a reporting-channel proxy, not a clinical signal:
- Positive rate by occupation: MD 0.75, PH 0.69, HP 0.56, missing 0.63, CN 0.41.
- Expedited manufacturer reports (rept_cod EXP) are 96.5% positive, and 51% of them list an MD/HP occupation.
- Spontaneous reports (PER) are 8.5% positive, and 36% list an MD/HP occupation.

So the gain mostly re-encodes who sends the report and through which channel. This is the same reason report type was rejected (ROC-AUC 0.964 in an earlier test). It would not generalise to a setting where that channel is absent.

## Kept
- n_reactions stays: removing it drops validation ROC-AUC from 0.691 to 0.677. Intake timing still needs confirming with the data owner.

## Implication
The seven intake fields are close to the limit of what this data can offer without reporting-channel information. A stronger model needs a different data source, not more features from this table.
