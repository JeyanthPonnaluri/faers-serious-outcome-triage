"""End-to-end tests of the Phase 1 pipeline on a tiny hand-made FAERS-format fixture."""
import pandas as pd
import pytest

from faers_triage.pipeline import run_pipeline

QUALITY = {"max_age_years": 120, "label_prevalence_fda_bounds": [0.45, 0.65]}


def write(path, header, rows):
    lines = ["$".join(header)] + ["$".join(map(str, r)) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    # caseid 1 has two versions: primaryid 11 (v2) must win over 10 (v1).
    write(d / "DEMO25Q1.txt", ["primaryid", "caseid", "caseversion", "age", "age_cod", "sex", "rept_cod", "occp_cod"], [
        (10, 1, 1, 40, "YR", "M", "EXP", "MD"),
        (11, 1, 2, 40, "YR", "F", "EXP", "MD"),
        (20, 2, 1, 6, "MON", "F", "PER", "CN"),
        (30, 3, 1, 150, "YR", "M", "EXP", "HP"),  # implausible age -> NULL
    ])
    write(d / "DRUG25Q1.txt", ["primaryid", "caseid", "drug_seq", "role_cod", "drugname"], [
        (10, 1, 1, "PS", "OLD"),      # dropped with version 10
        (11, 1, 1, "PS", "A"),
        (11, 1, 2, "SS", "B"),
        (20, 2, 1, "C", "C"),
        (30, 3, 1, "PS", "D"),
    ])
    write(d / "REAC25Q1.txt", ["primaryid", "caseid", "pt"], [
        (10, 1, "OLD"), (11, 1, "NAUSEA"), (11, 1, "RASH"), (30, 3, "PAIN"),
    ])
    write(d / "OUTC25Q1.txt", ["primaryid", "caseid", "outc_cod"], [
        (10, 1, "DE"),                # dropped with version 10: must not make case 1 serious
        (11, 1, "HO"),
        (30, 3, "OT"),
    ])
    return d


@pytest.fixture
def out(raw, tmp_path):
    data, reports = tmp_path / "data", tmp_path / "reports"
    run_pipeline(raw, data, reports, ["25Q1"], QUALITY)
    return data, reports


def test_quality_passes(out):
    _, reports = out
    import json
    report = json.loads((reports / "quality_report.json").read_text())
    assert report["status"] == "pass", report["failed"]


def test_dedup_keeps_latest_version_and_drops_its_children(out):
    data, _ = out
    cases = pd.read_parquet(data / "silver" / "cases.parquet")
    assert sorted(cases["primaryid"]) == [11, 20, 30]
    drugs = pd.read_parquet(data / "silver" / "drug.parquet")
    assert 10 not in set(drugs["primaryid"])


def test_gold_features_and_labels(out):
    data, _ = out
    g = pd.read_parquet(data / "gold" / "gold.parquet").set_index("primaryid")
    assert g.loc[11, "n_drugs"] == 2
    assert g.loc[11, "n_suspect"] == 2
    assert g.loc[11, "n_primary_suspect"] == 1
    assert g.loc[11, "n_reactions"] == 2
    assert g.loc[11, "label_fda"] == 1          # HO
    assert g.loc[11, "sex_f"] == 1
    assert g.loc[20, "age_years"] == pytest.approx(0.5)
    assert g.loc[20, "label_fda"] == 0          # no outcome rows
    assert pd.isna(g.loc[30, "age_years"])      # age 150 is invalid
    assert g.loc[30, "label_fda"] == 1          # OT is in the FDA set
    assert g.loc[30, "label_legacy"] == 0       # OT is not in the legacy set


def test_row_counts_match_source(out):
    data, _ = out
    import json
    m = json.loads((data / "manifest.json").read_text())
    for b in m["bronze"]:
        assert b["bronze_rows"] == b["source_rows"]
    assert m["quality_status"] == "pass"


def test_orphan_child_rows_are_warned_not_failed(raw, tmp_path):
    # An outcome row whose primaryid has no DEMO record anywhere is reported as a warning.
    with open(raw / "OUTC25Q1.txt", "a", encoding="latin-1") as f:
        f.write("999$9$HO\n")
    m = run_pipeline(raw, tmp_path / "d2", tmp_path / "r2", ["25Q1"], QUALITY)
    import json
    report = json.loads((tmp_path / "r2" / "quality_report.json").read_text())
    assert m["quality_status"] == "pass"
    assert "outc_rows_without_demo_record" in report["warned"]


def test_quality_fails_on_duplicate_gold_rows(raw, tmp_path, monkeypatch):
    # A hard failure must stop the pipeline: simulate a gold table with a duplicate key.
    import faers_triage.pipeline as pl
    real = pl.build_gold
    def broken(con, data_dir, manifest):
        real(con, data_dir, manifest)
        con.execute("CREATE OR REPLACE TABLE tmp_gold AS SELECT * FROM tmp_gold UNION ALL SELECT * FROM tmp_gold LIMIT 4")
        con.execute("COPY (SELECT * FROM tmp_gold) TO '" + str(data_dir / "gold" / "gold.parquet") + "' (FORMAT parquet)")
        con.execute("CREATE OR REPLACE VIEW gold AS SELECT * FROM read_parquet('" + str(data_dir / "gold" / "gold.parquet") + "')")
    monkeypatch.setattr(pl, "build_gold", broken)
    with pytest.raises(RuntimeError, match="quality checks failed"):
        run_pipeline(raw, tmp_path / "d3", tmp_path / "r3", ["25Q1"], QUALITY)


def test_deleted_case_is_removed_and_gate_still_passes(raw, tmp_path):
    # caseid 2 (primaryid 20) is listed in DELETE25Q1: it must disappear from silver and gold.
    (raw / "DELETE25Q1.txt").write_text(" \n2\n", encoding="latin-1")
    data, reports = tmp_path / "dd", tmp_path / "rr"
    m = run_pipeline(raw, data, reports, ["25Q1"], QUALITY)
    cases = pd.read_parquet(data / "silver" / "cases.parquet")
    assert 20 not in set(cases["primaryid"])
    assert m["deleted_versions_removed"] == 1
    assert m["quality_status"] == "pass"
