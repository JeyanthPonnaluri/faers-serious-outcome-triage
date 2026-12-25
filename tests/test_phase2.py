import numpy as np
import pandas as pd
import pytest

from faers_triage.evaluate import (
    bootstrap_ci,
    expected_calibration_error,
    operating_point,
    threshold_for_cost,
    threshold_for_recall,
)
from faers_triage.modeling import age_band, sex_label
from faers_triage.splits import make_split, quarter_key, sorted_quarters, time_split


def gold_quarters(quarters, per=100, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for q in quarters:
        for _ in range(per):
            rows.append({"quarter": q, "label_fda": int(rng.random() < 0.5)})
    return pd.DataFrame(rows)


def test_quarter_order_is_chronological():
    assert sorted_quarters(["25Q2", "24Q4", "25Q1"]) == ["24Q4", "25Q1", "25Q2"]
    assert quarter_key("25Q1") < quarter_key("25Q2") < quarter_key("26Q1")


def test_bad_quarter_format_is_rejected():
    with pytest.raises(ValueError):
        quarter_key("2025Q1")


def test_time_split_uses_latest_quarters_for_val_and_test():
    g = gold_quarters(["24Q3", "24Q4", "25Q1", "25Q2"])
    idx = time_split(g, ["24Q3", "24Q4"], "25Q1", "25Q2")
    assert set(g.quarter.iloc[idx["train"]]) == {"24Q3", "24Q4"}
    assert set(g.quarter.iloc[idx["val"]]) == {"25Q1"}
    assert set(g.quarter.iloc[idx["test"]]) == {"25Q2"}


def test_time_split_rejects_out_of_order_quarters():
    g = gold_quarters(["24Q4", "25Q1", "25Q2"])
    with pytest.raises(ValueError):
        time_split(g, ["25Q1"], "24Q4", "25Q2")  # train after val
    with pytest.raises(ValueError):
        time_split(g, ["24Q4"], "25Q2", "25Q1")  # test before val


def test_time_split_rejects_missing_quarter():
    g = gold_quarters(["24Q4", "25Q1"])
    with pytest.raises(ValueError):
        time_split(g, ["24Q4"], "25Q1", "25Q2")


def test_auto_mode_uses_time_split_with_three_quarters():
    g = gold_quarters(["24Q4", "25Q1", "25Q2"])
    idx, desc = make_split(g, "label_fda", "auto")
    assert desc["type"] == "time" and desc["time_validated"] is True
    assert desc["test_quarter"] == "25Q2"


def test_auto_mode_falls_back_and_says_so_with_one_quarter():
    g = gold_quarters(["25Q1"], per=400)
    idx, desc = make_split(g, "label_fda", "auto")
    assert desc["type"] == "stratified_random"
    assert desc["time_validated"] is False
    assert "future" in desc["warning"]
    total = sum(len(v) for v in idx.values())
    assert total == len(g) and len(set(np.concatenate(list(idx.values())))) == len(g)


def test_threshold_for_recall_hits_target_with_highest_threshold():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9])
    t = threshold_for_recall(y, p, 0.9)
    op = operating_point(y, p, t)
    assert op["recall"] >= 0.9
    # Highest such threshold: raising it just above t must drop recall below target.
    assert operating_point(y, p, t + 1e-6)["recall"] < 0.9


def test_threshold_for_cost_separates_perfectly_separable_data():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.6, 0.7, 0.8])
    t = threshold_for_cost(y, p, ratio=10)
    op = operating_point(y, p, t)
    assert op["fn"] == 0 and op["fp"] == 0


def test_cost_threshold_flags_everything_when_positives_dominate():
    # Every calibrated probability is above 1/(ratio+1), so flagging everyone is the cheapest rule:
    # excluding a positive costs 10, while flagging the one negative costs 1.
    y = np.array([1, 1, 0, 1])
    p = np.array([0.5, 0.6, 0.55, 0.7])
    t = threshold_for_cost(y, p, ratio=10)
    assert operating_point(y, p, t)["flagged_share"] == 1.0


def test_ece_is_zero_for_perfect_probabilities():
    y = np.array([0, 1, 0, 1])
    assert expected_calibration_error(y, y.astype(float)) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    y = np.array([0, 0, 0, 0])
    p = np.full(4, 0.9)
    assert expected_calibration_error(y, p) == pytest.approx(0.9, abs=1e-9)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + rng.random(2000) * 0.7, 0, 1)  # overlapping classes, so PR-AUC varies
    thr = 0.5
    ci = bootstrap_ci(y, p, thr, n=100, seed=1)
    point = operating_point(y, p, thr)["recall"]
    assert ci["recall"]["low"] <= point <= ci["recall"]["high"]
    assert ci["pr_auc"]["low"] < ci["pr_auc"]["high"]


def test_age_bands_and_sex_labels():
    age = pd.Series([10, 40, 70, np.nan])
    assert list(age_band(age)) == ["<18", "18-64", "65+", "unknown"]
    assert list(sex_label(pd.Series([1, 0, 0]), pd.Series([0, 1, 0]))) == ["F", "M", "unknown"]
