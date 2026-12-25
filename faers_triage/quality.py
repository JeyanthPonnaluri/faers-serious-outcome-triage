"""Data-quality checks run on the silver and gold layers.

Each check has a level: 'fail' blocks the pipeline, 'warn' is reported, 'info' is informational.
"""
from __future__ import annotations

import duckdb

from faers_triage.labels import FDA_SERIOUS_CODES

KNOWN_ROLE_CODES = ("PS", "SS", "C", "I")


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def _add(checks: list, name: str, value, passed: bool, level: str = "fail", detail: str = "") -> None:
    checks.append({
        "name": name,
        "value": None if value is None else float(value),
        "status": "pass" if passed else level,
        "detail": detail,
    })


def _info(checks: list, name: str, value, detail: str = "") -> None:
    checks.append({"name": name, "value": None if value is None else float(value), "status": "info", "detail": detail})


def run_checks(con: duckdb.DuckDBPyConnection, cfg: dict) -> dict:
    """Run all checks against the silver_* and gold views. Returns a report dict."""
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    checks: list[dict] = []
    max_age = cfg.get("max_age_years", 120)
    lo, hi = cfg.get("label_prevalence_fda_bounds", [0.0, 1.0])

    n_cases = q("SELECT count(*) FROM silver_cases")

    # Keys
    null_keys = q("SELECT count(*) FROM silver_cases WHERE primaryid IS NULL OR caseid IS NULL")
    _add(checks, "cases_keys_not_null", null_keys, null_keys == 0)
    dup_pid = q("SELECT count(*) - count(DISTINCT primaryid) FROM silver_cases")
    _add(checks, "cases_primaryid_unique", dup_pid, dup_pid == 0, detail="duplicate primaryids after dedup")
    dup_cid = q("SELECT count(*) - count(DISTINCT caseid) FROM silver_cases")
    _add(checks, "cases_caseid_unique", dup_cid, dup_cid == 0, detail="one row per case after dedup")

    # Referential integrity, checked on bronze (silver already drops children of superseded versions).
    for t in ("drug", "reac", "outc"):
        orphans = q(
            f"SELECT count(*) FROM bronze_{t} WHERE TRY_CAST(primaryid AS BIGINT) NOT IN "
            f"(SELECT TRY_CAST(primaryid AS BIGINT) FROM bronze_demo)")
        _add(checks, f"{t}_rows_without_demo_record", orphans, orphans == 0, level="warn",
             detail="child rows whose primaryid has no DEMO record in any quarter")
        dropped = q(
            f"SELECT count(*) FROM bronze_{t} WHERE TRY_CAST(primaryid AS BIGINT) IN "
            f"(SELECT TRY_CAST(primaryid AS BIGINT) FROM bronze_demo) "
            f"AND TRY_CAST(primaryid AS BIGINT) NOT IN (SELECT primaryid FROM silver_cases)")
        _info(checks, f"{t}_rows_of_superseded_versions_dropped", dropped,
              detail="expected: children of older case versions")

    # Code sets
    bad_outc = q(f"SELECT count(*) FROM silver_outc WHERE outc_cod IS NOT NULL AND outc_cod NOT IN ({_sql_list(FDA_SERIOUS_CODES)})")
    _add(checks, "outc_codes_known", bad_outc, bad_outc == 0, detail="OUTC_COD outside the FDA code set")
    bad_role = q(f"SELECT count(*) FROM silver_drug WHERE role_cod IS NOT NULL AND role_cod NOT IN ({_sql_list(KNOWN_ROLE_CODES)})")
    # Warn, not fail: codes outside the documented PS/SS/C/I set are not counted as suspects,
    # so they do not change the features. Undocumented codes must be reviewed, not silently accepted.
    _add(checks, "role_codes_known", bad_role, bad_role == 0, level="warn",
         detail="ROLE_COD outside documented PS/SS/C/I; not used as suspect. 25Q1 contains 'DN' (undocumented)")

    # Ranges
    bad_age = q(f"SELECT count(*) FROM silver_cases WHERE age_years < 0 OR age_years > {max_age}")
    _add(checks, "age_in_range", bad_age, bad_age == 0, detail=f"age_years outside 0..{max_age}")

    # Deletions: no surviving version may be on or before a quarter in which its case was deleted.
    still = q("SELECT count(*) FROM silver_cases c WHERE EXISTS (SELECT 1 FROM bronze_deletions x "
              "WHERE x.caseid = c.caseid AND x.quarter >= c.quarter)")
    _add(checks, "deleted_cases_absent", still, still == 0, detail="silver cases that a DELETE file removes")

    # Gold
    gold_rows = q("SELECT count(*) FROM gold")
    _add(checks, "gold_rows_equal_cases", gold_rows - n_cases, gold_rows == n_cases,
         detail="one gold row per kept case")
    dup_gold = q("SELECT count(*) - count(DISTINCT primaryid) FROM gold")
    _add(checks, "gold_primaryid_unique", dup_gold, dup_gold == 0)
    null_label = q("SELECT count(*) FROM gold WHERE label_fda IS NULL")
    _add(checks, "gold_label_not_null", null_label, null_label == 0)
    prev = q("SELECT avg(label_fda) FROM gold")
    _add(checks, "label_prevalence_fda_in_bounds", prev, lo <= prev <= hi, level="warn",
         detail=f"FDA-set positive rate; expected {lo}..{hi}")

    # Informational
    _info(checks, "share_cases_without_outcome_rows",
          q("SELECT avg(CASE WHEN primaryid IN (SELECT primaryid FROM silver_outc) THEN 0.0 ELSE 1.0 END) FROM silver_cases"),
          detail="treated as non-serious (label 0)")
    _info(checks, "share_age_missing_or_invalid", q("SELECT avg(CASE WHEN age_years IS NULL THEN 1.0 ELSE 0.0 END) FROM gold"))
    _info(checks, "label_prevalence_legacy", q("SELECT avg(label_legacy) FROM gold"), detail="DE/LT/HO only")

    failed = [c["name"] for c in checks if c["status"] == "fail"]
    warned = [c["name"] for c in checks if c["status"] == "warn"]
    return {
        "status": "fail" if failed else "pass",
        "failed": failed,
        "warned": warned,
        "checks": checks,
        "n_cases": int(n_cases),
        "n_gold": int(gold_rows),
    }
