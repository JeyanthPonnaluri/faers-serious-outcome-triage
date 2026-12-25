# Data card: FAERS 2025 Q1–Q4 (serious-outcome triage)

## Source
- FDA Adverse Event Reporting System (FAERS), quarterly ASCII releases 2025 Q1–Q4.
- Files per quarter: `DEMO`, `DRUG`, `REAC`, `OUTC` (`$`-delimited, latin-1), plus `DELETE<q>.txt` (cases removed that quarter; no file for Q1).
- Raw files are not redistributed in this repository (gitignored). Obtain them from the FDA release.

## What a row is
- One FAERS **case** = one patient-level adverse-event report, identified by `caseid`. Each case can have several
  versions (follow-ups), each with its own `primaryid`. The pipeline keeps the latest version of each case.

## Size after processing
- 1,465,808 cases after deduplication and deletions (one row per `caseid`). By quarter of kept version: 331,662 / 337,331 / 411,527 / 385,288.
- Child rows kept for those cases: DRUG 2,008,162 rows, REAC 1,432,926 rows, OUTC 304,027 rows, before version filtering. Counts after dedup are in `data/manifest.json` (gitignored).

## Known properties
- **Outcome rows exist only for cases coded with an outcome.** 43.9% of cases have no `OUTC` row and are treated as non-serious. This is a labelling assumption; confirm against the FAERS documentation.
- **Age:** about 38–42% of cases have no usable age after unit conversion, depending on quarter.
- **Sex:** unknown for about 17–21% of cases per quarter. Recall is much lower on this group (see MODEL_CARD).
- **Undocumented code:** `ROLE_COD = DN` appears in 14 drug rows. Not counted as a suspect drug. Meaning not confirmed.
- **Report type** (`rept_cod`: EXP, PER, DIR, 30DAY, 5DAY): EXP (expedited) is 95% serious. It is a label proxy and is excluded from modelling.
- **Reporter occupation** (`occp_cod`): consumers (CN) make up 41% of cases.

## Known biases
- **Voluntary reporting:** under-reporting of mild events and over-reporting of events that get attention.
- **Reporter mix** varies by drug, manufacturer and event.
- **Reporting rules change over time** (for example, the 2014 age-group tag). Trends across quarters need care.
- **Free-text drug and reaction names** (not normalised here) limit any drug-level analysis.

## Privacy
- The data is de-identified by FDA. Case IDs are FDA identifiers, not patient identifiers. Outputs in this repository are aggregate or case-level scores without names.
- Do not join this data to identifiable records.

## Lineage
- Every pipeline run writes `data/manifest.json` with the SHA-256 hash and row count of each raw file, and of each output.
- Quality checks are in `reports/quality_report.json`.

## Deletions
- A deletion in quarter Q removes every version of the case in quarters up to Q. Later versions survive. 3,670 superseded versions removed.
- Q1 has no deletion file, so Q1-only deletions are not applied.

## Quarters available
- 2025 Q1–Q4. Positive rate by quarter: 54.0%, 55.1%, 57.6%, 56.7%. The rise is a drift risk for any time-based claim.
