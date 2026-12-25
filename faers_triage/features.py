"""Intake-time features. Only fields recorded when the report is filed are used."""
from __future__ import annotations

import pandas as pd

# FAERS age_cod units expressed in years.
AGE_UNIT_YEARS = {"YR": 1.0, "DEC": 10.0, "MON": 1 / 12, "WK": 1 / 52.1775, "DY": 1 / 365.25, "HR": 1 / 8766}
FEATURE_COLUMNS = ["age_years", "sex_f", "sex_m", "n_drugs", "n_suspect", "n_primary_suspect", "n_reactions"]


def age_in_years(age: pd.Series, age_cod: pd.Series) -> pd.Series:
    """Convert age to years. Missing, unknown units, and values outside 0-120 become NaN."""
    value = pd.to_numeric(age, errors="coerce")
    years = value * age_cod.str.upper().map(AGE_UNIT_YEARS)
    return years.where(years.between(0, 120))


def build_features(demo: pd.DataFrame, drug: pd.DataFrame, reac: pd.DataFrame) -> pd.DataFrame:
    """One row per primaryid. Counts are 0 when a case has no child rows."""
    sex = demo["sex"].str.upper()
    feats = pd.DataFrame(
        {
            "age_years": age_in_years(demo["age"], demo["age_cod"]).to_numpy(),
            "sex_f": (sex == "F").astype(int).to_numpy(),
            "sex_m": (sex == "M").astype(int).to_numpy(),
        },
        index=pd.Index(demo["primaryid"], name="primaryid"),
    )
    role = drug["role_cod"].str.upper()
    counts = {
        "n_drugs": drug.groupby("primaryid").size(),
        "n_suspect": drug[role.isin(["PS", "SS"])].groupby("primaryid").size(),
        "n_primary_suspect": drug[role.eq("PS")].groupby("primaryid").size(),
        "n_reactions": reac.groupby("primaryid").size(),
    }
    for name, series in counts.items():
        feats[name] = series.reindex(feats.index).fillna(0).astype(int)
    return feats[FEATURE_COLUMNS]
