# Unknown-sex recall gap (held-out quarter 25Q4, pre-DAG-run model)

Threshold: LightGBM raw-score threshold for 90% recall, set on validation (0.3727).

| Group | n | Positive rate | Recall | Flag rate | ROC-AUC |
|---|---|---|---|---|---|
| Female | 184,311 | 0.571 | 0.946 | 0.909 | 0.696 |
| Male | 121,907 | 0.652 | 0.984 | 0.960 | 0.702 |
| Unknown sex | 79,070 | 0.425 | 0.653 | 0.464 | 0.713 |

Unknown-sex cases differ from known-sex cases: age missing 77.5% vs 28.3%; mean reactions 2.87 vs 3.66; mean drugs 3.81 vs 4.95; positive rate 0.425 vs ~0.61.

Reading: within the unknown-sex group the model ranks cases as well as it does elsewhere (AUC 0.713). The gap comes from a shared threshold. Unknown-sex cases score lower on average, so the single global cut-off catches fewer of their positives. This is a calibration/threshold shift across groups, not a ranking failure, and it is tied to sparse, low-information reports.

Caveats: one quarter; a correlation, not a causal finding; group-specific thresholds would need a fairness and policy decision before use.
