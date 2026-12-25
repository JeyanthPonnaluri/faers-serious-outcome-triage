"""Outcome label definitions. This is the single source of truth for the target."""
from __future__ import annotations

import pandas as pd

# FAERS OUTC_COD values that mark a report as serious (FDA data dictionary):
# DE death, LT life-threatening, HO hospitalization, DS disability,
# CA congenital anomaly, RI required intervention, OT other serious (important medical event).
FDA_SERIOUS_CODES = frozenset({"DE", "LT", "HO", "DS", "CA", "RI", "OT"})

# Definition used by the legacy scripts. Kept only to report how sensitive results are to the label.
LEGACY_SERIOUS_CODES = frozenset({"DE", "LT", "HO"})


def make_labels(outc: pd.DataFrame, serious_codes: frozenset = FDA_SERIOUS_CODES) -> pd.Series:
    """Return a 0/1 Series indexed by primaryid.

    A case is 1 if any of its outcome rows has a serious code. Cases with no
    outcome rows are absent from the result; the caller decides how to treat them.
    """
    codes = outc["outc_cod"].str.strip().str.upper()
    is_serious = codes.isin(serious_codes)
    return is_serious.groupby(outc["primaryid"]).max().astype(int).rename("serious")
