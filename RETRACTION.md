# Retraction of earlier results

The headline results in the earlier docs (`PROJECT_OVERVIEW.md`, `SUMMARY.md`,
`precision_optimization_summary.md`, now in `archive/legacy_docs/`) should not be used.

| Claim in earlier docs | Status | Reason |
|---|---|---|
| LightGBM F1 = 0.4711 / 0.4756 | Not reproduced | No code path in the current package produces it; the legacy scripts that did use a synthetic target and a test-set threshold. |
| 100% sensitivity, 0 false negatives | Withdrawn | Flagging almost every case achieves this trivially. Precision was 27.9%, equal to the base rate. |
| F1 = 0.4711 next to sensitivity 100% and precision 27.9% | Internally inconsistent | Those two values give F1 ≈ 0.436. |
| "Zero data leakage" | Withdrawn | Not tested. The legacy outcome generator derived the label from the features. |
| Serious rate 28% (DE/LT/HO only) | Superseded | See label definition below. |
| "2,199 preventable serious events", "231,527× risk concentration", "smoking gun" | Withdrawn | Causal and population claims the data cannot support. |

The legacy scripts remain in `archive/legacy_scripts/` for reference only. Some
produce outcomes from a generator (`create_enhanced_sample_data` in
`precision_optimized_faers_production.py`); do not treat their metrics as evidence.
