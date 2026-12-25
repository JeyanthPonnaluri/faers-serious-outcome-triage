"""Load the quarterly FAERS ASCII files, deduplicate cases, and restrict child tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLES = ("DEMO", "DRUG", "REAC", "OUTC")
# FAERS files are '$'-delimited. Read everything as text so IDs keep their leading digits.
READ_KW = dict(sep="$", dtype=str, encoding="latin1", low_memory=False, keep_default_na=False)


def load_table(data_dir: str | Path, name: str, quarter: str = "25Q1") -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / f"{name}{quarter}.txt", **READ_KW)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def deduplicate_cases(demo: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per caseid: the highest caseversion, ties broken by highest primaryid.

    FAERS publishes follow-up versions of a case as new primaryids. Keeping every
    version would count one patient several times.
    """
    d = demo.assign(
        _ver=pd.to_numeric(demo["caseversion"], errors="coerce"),
        _pid=pd.to_numeric(demo["primaryid"], errors="coerce"),
    ).sort_values(["caseid", "_ver", "_pid"])
    latest = d.drop_duplicates("caseid", keep="last")
    out = latest.drop(columns=["_ver", "_pid"]).reset_index(drop=True)
    assert out["caseid"].is_unique, "caseid must be unique after deduplication"
    assert out["primaryid"].is_unique, "primaryid must be unique after deduplication"
    return out


def load_clean(data_dir: str | Path, quarter: str = "25Q1") -> dict[str, pd.DataFrame]:
    """Load all four tables, keep the latest version of each case, and filter child tables to those cases."""
    tables = {name: load_table(data_dir, name, quarter) for name in TABLES}
    demo = deduplicate_cases(tables["DEMO"])
    keep = set(demo["primaryid"])
    out = {"DEMO": demo}
    for name in ("DRUG", "REAC", "OUTC"):
        t = tables[name]
        out[name] = t[t["primaryid"].isin(keep)].reset_index(drop=True)
    return out
