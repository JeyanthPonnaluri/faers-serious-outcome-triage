# Product framing

## What this project is
A research prototype that asks one question: **how much can intake-time information tell us about whether an adverse-event report is serious?**

The answer so far is "some, but not enough to triage". On a time split (train 2025 Q1–Q2, test 2025 Q4), the best model catches 91.5% of serious reports but still flags 83% of all reports. Ranking holds up over time, but calibration drifts. That is a result, and the project is framed around it.

## Who it is for
- Pharmacovigilance and data-science teams deciding whether a triage model is worth building.
- Reviewers who want to see where intake information fails (children, unknown age, certain reporter types).

## Who it is not for (yet)
- Case processors who would act on flags. The model cannot yet justify changing a review queue.
- Any clinical or regulatory decision.

## Decision this supports
- **Go / no-go on building a triage model:** the evidence says intake fields alone are not enough. The next step is adding information that is genuinely available at intake and that does not restate the outcome, and validating over time.

## What must be true before any product claim
1. Time-based validation on three or more quarters. **Done once** (train 25Q1–Q2, test 25Q4). It needs repeating on each new quarter, with recalibration.
2. A decision on whether `OT` belongs in the positive class, agreed with a pharmacovigilance reviewer.
3. Confirmed intake timing for every feature, especially `n_reactions`.
4. Slice performance that meets a documented threshold for under-18s, unknown-age and unknown-sex cases. Currently it does not: unknown-sex recall is 0.65.
5. Human review: the output is decision support, and every flag is reviewed by a trained person.
6. Monitoring (see `MODEL_CARD.md`) in place before use.

## Honest value proposition (current)
- At a 90% recall target, the model flags 83% of reports instead of 100% on the later quarter. Reviewers would still read most reports.
- Its probabilities drift between quarters, so they must be recalibrated before being communicated. Discrimination is moderate (ROC-AUC 0.72 on the later quarter).

## What to say if asked "does it work?"
"It ranks seriousness better than chance and is well calibrated, but at a recall that would matter for safety it still flags most reports. It isn't ready to change any workflow, and we haven't tested it over time yet."
