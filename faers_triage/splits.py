"""Train / validation / test splits.

Time split (preferred): test = latest quarter, validation = the quarter before, train = all earlier quarters.
Stratified random split (fallback when fewer than three quarters exist). It is NOT time-validated and is
labelled as such in every report.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_QUARTER = re.compile(r"^(\d{2})Q([1-4])$")


def quarter_key(q: str) -> tuple[int, int]:
    """'25Q1' -> (25, 1). Sorts quarters chronologically; raises on any other format."""
    m = _QUARTER.match(q)
    if not m:
        raise ValueError(f"unrecognised quarter label: {q!r}")
    return int(m.group(1)), int(m.group(2))


def sorted_quarters(quarters) -> list[str]:
    return sorted(set(quarters), key=quarter_key)


def time_split(gold: pd.DataFrame, train_quarters, val_quarter: str, test_quarter: str) -> dict[str, np.ndarray]:
    """Positional indices for a strict time split. Raises if the quarters are not in order."""
    v, t = quarter_key(val_quarter), quarter_key(test_quarter)
    if not all(quarter_key(q) < v for q in train_quarters):
        raise ValueError("every train quarter must be before the validation quarter")
    if not v < t:
        raise ValueError("validation quarter must be before the test quarter")
    present = set(gold["quarter"].unique())
    missing = ({*train_quarters, val_quarter, test_quarter}) - present
    if missing:
        raise ValueError(f"quarters not in gold data: {sorted(missing)}")
    q = gold["quarter"]
    return {
        "train": np.flatnonzero(q.isin(list(train_quarters)).to_numpy()),
        "val": np.flatnonzero((q == val_quarter).to_numpy()),
        "test": np.flatnonzero((q == test_quarter).to_numpy()),
    }


def stratified_split(y: pd.Series, seed: int = 42) -> dict[str, np.ndarray]:
    """60/20/20 stratified random split. Not time-validated."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y.to_numpy(), random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y.to_numpy()[rest], random_state=seed)
    return {"train": tr, "val": va, "test": te}


def make_split(gold: pd.DataFrame, label: str, mode: str = "auto", seed: int = 42) -> tuple[dict, dict]:
    """Return (indices, description). mode: 'auto' uses time if >= 3 quarters, else stratified."""
    quarters = sorted_quarters(gold["quarter"].unique())
    use_time = mode == "time" or (mode == "auto" and len(quarters) >= 3)
    if mode == "time" and len(quarters) < 3:
        raise ValueError("time split needs at least three quarters")
    if use_time:
        test_q, val_q = quarters[-1], quarters[-2]
        train_q = quarters[:-2]
        idx = time_split(gold, train_q, val_q, test_q)
        desc = {"type": "time", "train_quarters": train_q, "val_quarter": val_q, "test_quarter": test_q,
                "time_validated": True}
    else:
        idx = stratified_split(gold[label], seed)
        desc = {"type": "stratified_random", "quarters_available": quarters,
                "time_validated": False,
                "warning": "Random split across one quarter; does not test performance on future reports."}
    return idx, desc
