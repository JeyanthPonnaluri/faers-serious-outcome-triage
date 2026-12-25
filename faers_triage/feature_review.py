"""Feature review: ablation of intake features on the same split and the same fixed LightGBM settings.

Compared feature sets:
  current            the Phase 2 features
  no_reactions       current minus n_reactions
  plus_report_type   current plus REPT_COD one-hot

Hyperparameters are fixed to the Phase 2 tuned values for all sets, so the comparison isolates the features.
That slightly favours the current set, which those values were tuned on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from faers_triage.evaluate import discrimination, operating_point, threshold_for_recall
from faers_triage.features import FEATURE_COLUMNS
from faers_triage.modeling import fit_isotonic, load_gold
from faers_triage.splits import make_split

LABEL = "label_fda"
REPT_CATEGORIES = ["EXP", "PER", "DIR", "30DAY", "5DAY"]


def build_sets(gold: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = gold[FEATURE_COLUMNS].astype(float).copy()
    rept = gold["rept_cod"].fillna("").str.upper()
    onehot = pd.DataFrame({f"rept_{c}": (rept == c).astype(float) for c in REPT_CATEGORIES}, index=gold.index)
    onehot["rept_other"] = (~rept.isin(REPT_CATEGORIES)).astype(float)
    return {
        "current": base,
        "no_reactions": base.drop(columns=["n_reactions"]),
        "plus_report_type": pd.concat([base, onehot], axis=1),
    }


def evaluate_set(X: pd.DataFrame, y: np.ndarray, idx: dict, params: dict, n_rounds: int, recall_target: float) -> dict:
    Xtr, ytr = X.iloc[idx["train"]], y[idx["train"]]
    Xva, yva = X.iloc[idx["val"]], y[idx["val"]]
    Xte, yte = X.iloc[idx["test"]], y[idx["test"]]
    model = lgb.train({**params, "objective": "binary", "verbosity": -1, "bagging_freq": 1},
                      lgb.Dataset(Xtr, label=ytr, params={"feature_pre_filter": False}), num_boost_round=n_rounds)
    pva, pte = model.predict(Xva), model.predict(Xte)
    iso = fit_isotonic(pva, yva)
    thr = threshold_for_recall(yva, pva, recall_target)
    return {
        "test_discrimination_calibrated": discrimination(yte, iso.predict(pte)),
        "test_recall_target": {"target": recall_target, **operating_point(yte, pte, thr)},
    }


def run(gold_path: str, params: dict, n_rounds: int, recall_target: float, seed: int, out_dir: str) -> dict:
    gold = load_gold(gold_path)
    idx, split_desc = make_split(gold, LABEL, "auto", seed)
    y = gold[LABEL].to_numpy()
    sets = build_sets(gold)
    results = {name: evaluate_set(X, y, idx, params, n_rounds, recall_target) for name, X in sets.items()}
    report = {
        "split": split_desc["type"], "time_validated": split_desc["time_validated"],
        "hyperparameters": {"fixed_from_phase2": params, "boosting_rounds": n_rounds},
        "feature_sets": {k: list(v.columns) for k, v in sets.items()},
        "results": results,
        "caveat": "rept_cod (report type) is recorded when the report is submitted, and expedited (EXP) "
                  "reports are the regulatory category for serious events. It is therefore close to a restatement "
                  "of the label, not an independent intake signal. See the interpretation in the README.",
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "feature_review.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="data/gold/gold.parquet")
    ap.add_argument("--phase2-report", default="reports/phase2_report.json")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    p2 = json.loads(Path(args.phase2_report).read_text())
    tuned = p2["lightgbm_tuning"]["best_params"]
    rounds = p2["lightgbm_tuning"]["best_iteration"]
    rep = run(args.gold, tuned, rounds, 0.90, 42, args.out)
    print(json.dumps({k: v["test_discrimination_calibrated"] for k, v in rep["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
