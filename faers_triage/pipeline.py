"""Phase 1 pipeline: raw FAERS files -> bronze -> silver -> gold, as Parquet.

Layers
  bronze  raw text read as-is into Parquet, one partition per quarter; row counts checked against the source
  silver  one row per case (latest version across all quarters), typed columns, child tables filtered to kept cases
  gold    one row per case: intake-only features and labels, ready for modelling

Run:  python -m faers_triage.pipeline --raw-dir Datasets --data-dir data --config configs/pipeline.yaml
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from faers_triage import __version__
from faers_triage.features import AGE_UNIT_YEARS
from faers_triage.labels import FDA_SERIOUS_CODES, LEGACY_SERIOUS_CODES
from faers_triage.quality import run_checks

TABLES = ("DEMO", "DRUG", "REAC", "OUTC")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_row_count(path: Path) -> int:
    """Independent row count (Python csv module) used to check the DuckDB read."""
    with open(path, encoding="latin-1", newline="") as f:
        return sum(1 for _ in csv.reader(f, delimiter="$", quoting=csv.QUOTE_NONE)) - 1


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ingest_bronze(con, raw_dir: Path, data_dir: Path, quarter: str, manifest: dict) -> None:
    for t in TABLES:
        src = raw_dir / f"{t}{quarter}.txt"
        out = data_dir / "bronze" / t.lower() / f"quarter={quarter}" / "part-0.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY (SELECT * FROM read_csv('{src}', delim='$', header=true, all_varchar=true, "
            f"quote='', escape='', encoding='latin-1')) TO '{out}' (FORMAT parquet)"
        )
        bronze_rows = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
        source_rows = csv_row_count(src)
        if bronze_rows != source_rows:
            raise RuntimeError(f"{src.name}: bronze has {bronze_rows} rows, source has {source_rows}")
        manifest["bronze"].append({
            "table": t, "quarter": quarter, "source_file": src.name,
            "source_sha256": sha256_file(src), "source_rows": source_rows, "bronze_rows": bronze_rows,
        })


def ingest_deletions(raw_dir: Path, data_dir: Path, quarter: str, manifest: dict) -> None:
    """FAERS publishes DELETE<quarter>.txt: case IDs removed in that quarter. Missing files are recorded, not guessed."""
    src = raw_dir / f"DELETE{quarter}.txt"
    if not src.exists():
        manifest.setdefault("missing_deletion_files", []).append(quarter)
        return
    ids, bad = [], []
    with open(src, encoding="latin-1") as f:
        for line in f:
            s = line.strip().strip("$").strip()
            if not s:
                continue  # the file starts with a blank header line
            (ids if s.isdigit() else bad).append(int(s) if s.isdigit() else s[:40])
    if bad:
        raise RuntimeError(f"{src.name}: non-numeric lines, first: {bad[:3]}")
    out = data_dir / "bronze" / "deletions" / f"quarter={quarter}" / "part-0.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"caseid": pd.Series(ids, dtype="int64")}).to_parquet(out, index=False)
    manifest["bronze"].append({
        "table": "DELETE", "quarter": quarter, "source_file": src.name,
        "source_sha256": sha256_file(src), "source_rows": len(ids), "bronze_rows": len(ids),
    })


def _bronze_view(data_dir: Path, t: str) -> str:
    return f"read_parquet('{data_dir / 'bronze' / t.lower()}/*/part-0.parquet', hive_partitioning=true)"


def build_silver(con, data_dir: Path, manifest: dict) -> None:
    for t in TABLES:
        con.execute(f"CREATE OR REPLACE VIEW bronze_{t.lower()} AS SELECT * FROM {_bronze_view(data_dir, t)}")

    null_keys = con.execute(
        "SELECT count(*) FROM bronze_demo WHERE primaryid IS NULL OR caseid IS NULL").fetchone()[0]
    if null_keys:
        raise RuntimeError(f"{null_keys} DEMO rows with null primaryid/caseid; refusing to deduplicate")

    # One row per case across all quarters: highest caseversion, ties to highest primaryid.
    deletions = sorted((data_dir / "bronze" / "deletions").glob("quarter=*/part-0.parquet"))
    if deletions:
        con.execute(f"CREATE OR REPLACE VIEW bronze_deletions AS "
                    f"SELECT * FROM read_parquet('{data_dir / 'bronze' / 'deletions'}/*/part-0.parquet', "
                    f"hive_partitioning=true)")
    else:
        con.execute("CREATE OR REPLACE VIEW bronze_deletions AS "
                    "SELECT CAST(NULL AS BIGINT) AS caseid, CAST(NULL AS VARCHAR) AS quarter WHERE false")
    # A deletion in quarter Q removes every version of that case in quarters <= Q.
    # Later versions (quarter > Q) survive. Quarter labels sort correctly as strings ('25Q2' < '25Q3').
    con.execute("""
        CREATE OR REPLACE TABLE live_demo AS
        SELECT d.* FROM bronze_demo d
        WHERE NOT EXISTS (
            SELECT 1 FROM bronze_deletions x
            WHERE x.caseid = TRY_CAST(d.caseid AS BIGINT) AND x.quarter >= d.quarter)
    """)
    manifest["deleted_versions_removed"] = int(
        con.execute("SELECT (SELECT count(*) FROM bronze_demo) - (SELECT count(*) FROM live_demo)").fetchone()[0])
    con.execute("""
        CREATE OR REPLACE TABLE tmp_cases AS
        WITH ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY caseid
                ORDER BY TRY_CAST(caseversion AS INTEGER) DESC NULLS LAST,
                         TRY_CAST(primaryid AS BIGINT) DESC NULLS LAST) AS rn
            FROM live_demo),
        latest AS (SELECT * FROM ranked WHERE rn = 1),
        typed AS (
            SELECT *,
                   TRY_CAST(age AS DOUBLE) AS age_num,
                   CASE upper(age_cod) """ + " ".join(f"WHEN '{u}' THEN {f!r}" for u, f in AGE_UNIT_YEARS.items()) + """
                   END AS age_factor
            FROM latest)
        SELECT TRY_CAST(primaryid AS BIGINT) AS primaryid,
               TRY_CAST(caseid AS BIGINT) AS caseid,
               TRY_CAST(caseversion AS INTEGER) AS caseversion,
               quarter,
               upper(sex) AS sex,
               occp_cod, rept_cod,
               CASE WHEN age_num * age_factor BETWEEN 0 AND 120 THEN age_num * age_factor END AS age_years
        FROM typed
    """)
    con.execute("""
        CREATE OR REPLACE TABLE tmp_drug AS
        SELECT TRY_CAST(primaryid AS BIGINT) AS primaryid, upper(role_cod) AS role_cod, drugname, quarter
        FROM bronze_drug
        WHERE TRY_CAST(primaryid AS BIGINT) IN (SELECT primaryid FROM tmp_cases)
    """)
    con.execute("""
        CREATE OR REPLACE TABLE tmp_reac AS
        SELECT TRY_CAST(primaryid AS BIGINT) AS primaryid, pt, quarter
        FROM bronze_reac
        WHERE TRY_CAST(primaryid AS BIGINT) IN (SELECT primaryid FROM tmp_cases)
    """)
    con.execute("""
        CREATE OR REPLACE TABLE tmp_outc AS
        SELECT TRY_CAST(primaryid AS BIGINT) AS primaryid, upper(trim(outc_cod)) AS outc_cod, quarter
        FROM bronze_outc
        WHERE TRY_CAST(primaryid AS BIGINT) IN (SELECT primaryid FROM tmp_cases)
    """)
    _write_and_view(con, data_dir, manifest, {
        "cases": "tmp_cases", "drug": "tmp_drug", "reac": "tmp_reac", "outc": "tmp_outc",
    }, layer="silver")


def build_gold(con, data_dir: Path, manifest: dict) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE tmp_gold AS
        WITH dc AS (
            SELECT primaryid,
                   count(*) AS n_drugs,
                   sum(CASE WHEN role_cod IN ('PS','SS') THEN 1 ELSE 0 END) AS n_suspect,
                   sum(CASE WHEN role_cod = 'PS' THEN 1 ELSE 0 END) AS n_primary_suspect
            FROM silver_drug GROUP BY primaryid),
        rc AS (SELECT primaryid, count(*) AS n_reactions FROM silver_reac GROUP BY primaryid),
        lab AS (
            SELECT primaryid,
                   max(CASE WHEN outc_cod IN ({_sql_list(FDA_SERIOUS_CODES)}) THEN 1 ELSE 0 END) AS label_fda,
                   max(CASE WHEN outc_cod IN ({_sql_list(LEGACY_SERIOUS_CODES)}) THEN 1 ELSE 0 END) AS label_legacy
            FROM silver_outc GROUP BY primaryid)
        SELECT c.primaryid, c.caseid, c.quarter,
               c.age_years,
               c.occp_cod, c.rept_cod,
               CASE WHEN c.sex = 'F' THEN 1 ELSE 0 END AS sex_f,
               CASE WHEN c.sex = 'M' THEN 1 ELSE 0 END AS sex_m,
               coalesce(dc.n_drugs, 0) AS n_drugs,
               coalesce(dc.n_suspect, 0) AS n_suspect,
               coalesce(dc.n_primary_suspect, 0) AS n_primary_suspect,
               coalesce(rc.n_reactions, 0) AS n_reactions,
               coalesce(lab.label_fda, 0) AS label_fda,
               coalesce(lab.label_legacy, 0) AS label_legacy
        FROM silver_cases c
        LEFT JOIN dc USING (primaryid)
        LEFT JOIN rc USING (primaryid)
        LEFT JOIN lab USING (primaryid)
        ORDER BY c.primaryid
    """)
    _write_and_view(con, data_dir, manifest, {"gold": "tmp_gold"}, layer="gold")


def _write_and_view(con, data_dir: Path, manifest: dict, tables: dict, layer: str) -> None:
    """Write each temp table to Parquet, then expose it as a view over that file."""
    out_dir = data_dir / layer
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tmp in tables.items():
        out = out_dir / f"{name}.parquet"
        con.execute(f"COPY (SELECT * FROM {tmp}) TO '{out}' (FORMAT parquet)")
        con.execute(f"CREATE OR REPLACE VIEW {layer}_{name} AS SELECT * FROM read_parquet('{out}')"
                    if layer == "silver" else f"CREATE OR REPLACE VIEW gold AS SELECT * FROM read_parquet('{out}')")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
        manifest["outputs"].append({
            "layer": layer, "name": name, "path": str(out.relative_to(data_dir)),
            "rows": rows, "sha256": sha256_file(out),
        })


def run_pipeline(raw_dir, data_dir, reports_dir, quarters, quality_cfg: dict) -> dict:
    raw_dir, data_dir, reports_dir = Path(raw_dir), Path(data_dir), Path(reports_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    manifest = {
        "pipeline_version": __version__, "created_at": _utc_now(), "duckdb_version": duckdb.__version__,
        "quarters": list(quarters), "bronze": [], "outputs": [],
    }
    for q in quarters:
        ingest_bronze(con, raw_dir, data_dir, q, manifest)
        ingest_deletions(raw_dir, data_dir, q, manifest)
    build_silver(con, data_dir, manifest)
    build_gold(con, data_dir, manifest)

    report = run_checks(con, quality_cfg)
    manifest["quality_status"] = report["status"]
    (reports_dir / "quality_report.json").write_text(json.dumps(report, indent=2))
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if report["status"] == "fail":
        raise RuntimeError(f"quality checks failed: {report['failed']}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="Datasets")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    m = run_pipeline(args.raw_dir, args.data_dir, args.reports_dir, cfg["quarters"], cfg["quality"])
    print(json.dumps({"quality_status": m["quality_status"], "outputs": [(o["name"], o["rows"]) for o in m["outputs"]]}, indent=2))


if __name__ == "__main__":
    main()
