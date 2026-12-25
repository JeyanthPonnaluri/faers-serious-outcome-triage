"""Phase 2 driver.

Protocol (test data is scored only at the end, after every choice is made on validation):
  1. Split by time (or stratified, flagged as not time-validated).
  2. Fit logistic regression (baseline) and tune LightGBM with Optuna on validation PR-AUC.
  3. Calibrate each model with isotonic regression fitted on validation.
  4. Choose two operating thresholds on validation: recall target, and minimum FN*ratio + FP.
  5. Score test once: discrimination, calibration, operating points, cost sensitivity, bootstrap CIs.
  6. Slice analysis and SHAP importance on test.

Run: python -m faers_triage.modeling --gold data/gold/gold.parquet --config configs/phase2.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from faers_triage.evaluate import (
    bootstrap_ci,
    discrimination,
    operating_point,
    threshold_for_cost,
    threshold_for_recall,
)
from faers_triage.features import FEATURE_COLUMNS
from faers_triage.splits import make_split

LABEL = "label_fda"
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_gold(path: str) -> pd.DataFrame:
    return pd.read_parquet(path).sort_values("primaryid").reset_index(drop=True)


def fit_logistic(Xtr: pd.DataFrame, ytr: np.ndarray):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000)).fit(Xtr, ytr)


def tune_lightgbm(Xtr, ytr, Xva, yva, n_trials: int, seed: int):
    # feature_pre_filter=False: min_child_samples changes between trials, and LightGBM
    # otherwise refuses to reuse a pre-filtered dataset with a smaller min_data_in_leaf.
    ds_params = {"feature_pre_filter": False}
    dtr = lgb.Dataset(Xtr, label=ytr, params=ds_params)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr, params=ds_params)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary", "verbosity": -1, "seed": seed, "bagging_freq": 1,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        trial.set_user_attr("best_iteration", int(booster.best_iteration))
        return float(average_precision_score(yva, booster.predict(Xva, num_iteration=booster.best_iteration)))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    params = {"objective": "binary", "verbosity": -1, "seed": seed, "bagging_freq": 1, **best.params}
    model = lgb.train(params, dtr, num_boost_round=best.user_attrs["best_iteration"])
    info = {
        "n_trials": len(study.trials),
        "best_params": best.params,
        "best_iteration": best.user_attrs["best_iteration"],
        "best_validation_pr_auc": round(float(best.value), 4),
    }
    return model, info


def fit_isotonic(p_val, y_val) -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_val, y_val)


def age_band(age: pd.Series) -> np.ndarray:
    return np.select([age.isna(), age < 18, age < 65], ["unknown", "<18", "18-64"], default="65+")


def sex_label(sex_f: pd.Series, sex_m: pd.Series) -> np.ndarray:
    return np.select([sex_f == 1, sex_m == 1], ["F", "M"], default="unknown")


def slice_table(df: pd.DataFrame, col: str, thr: float, min_n: int) -> dict:
    rows = []
    for val, g in df.groupby(col):
        if len(g) < min_n:
            continue
        yy, pp = g["y"].to_numpy(), g["p"].to_numpy()
        op = operating_point(yy, pp, thr)
        entry = {"value": str(val), "n": int(len(g)), "prevalence": round(float(yy.mean()), 4),
                 "recall": op["recall"], "precision": op["precision"], "flagged_share": op["flagged_share"]}
        if yy.min() != yy.max():
            entry["pr_auc"] = round(float(average_precision_score(yy, pp)), 4)
        rows.append(entry)
    recalls = [r["recall"] for r in rows]
    return {"rows": rows, "recall_gap_max_minus_min": round(max(recalls) - min(recalls), 4) if recalls else None}


def run(gold_path: str, cfg: dict, reports_dir: str, models_dir: str) -> dict:
    seed = cfg["seed"]
    gold = load_gold(gold_path)
    idx, split_desc = make_split(gold, LABEL, cfg["split"]["mode"], seed)
    X = gold[FEATURE_COLUMNS].astype(float)
    y = gold[LABEL].to_numpy()
    Xtr, ytr = X.iloc[idx["train"]], y[idx["train"]]
    Xva, yva = X.iloc[idx["val"]], y[idx["val"]]
    Xte, yte = X.iloc[idx["test"]], y[idx["test"]]
    slice_meta = gold.iloc[idx["test"]][["occp_cod", "rept_cod", "age_years", "sex_f", "sex_m"]].reset_index(drop=True)

    split_desc.update({
        "sizes": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
        "prevalence": {"train": round(float(ytr.mean()), 4), "val": round(float(yva.mean()), 4),
                       "test": round(float(yte.mean()), 4)},
    })

    lr = fit_logistic(Xtr, ytr)
    lgbm, tuning = tune_lightgbm(Xtr, ytr, Xva, yva, cfg["optuna_trials"], seed)
    raw = {
        "logistic_regression": (lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]),
        "lightgbm": (lgbm.predict(Xva), lgbm.predict(Xte)),
    }

    dec = cfg["decision"]
    results, calibrators, thresholds = {}, {}, {}
    for name, (pva, pte) in raw.items():
        iso = fit_isotonic(pva, yva)
        cva, cte = iso.predict(pva), iso.predict(pte)
        # Recall target: chosen on RAW scores. Isotonic output has few distinct values, so a threshold on
        # calibrated probabilities can only hit recall levels at plateau edges. Isotonic is monotone, so a
        # raw-score threshold flags exactly the same kind of ranking and hits the target precisely.
        thr_rec_raw = threshold_for_recall(yva, pva, dec["recall_target"])
        thr_rec_prob = float(iso.predict([thr_rec_raw])[0])  # calibrated probability at that cut
        # Cost rule needs probabilities to mean what they say, so it uses calibrated scores.
        thr_cost = threshold_for_cost(yva, cva, dec["cost_ratio"])
        calibrators[name] = iso
        thresholds[name] = {"recall_target_raw_score": thr_rec_raw,
                            "recall_target_calibrated_probability": thr_rec_prob,
                            "cost_ratio": thr_cost}
        results[name] = {
            "validation_discrimination_calibrated": discrimination(yva, cva),
            "validation_recall_at_recall_target": operating_point(yva, pva, thr_rec_raw)["recall"],
            "test_discrimination_raw": discrimination(yte, pte),
            "test_discrimination_calibrated": discrimination(yte, cte),
            "operating_points_test": {
                "recall_target": {"target_recall": dec["recall_target"],
                                  "calibrated_probability_equivalent": round(thr_rec_prob, 4),
                                  **operating_point(yte, pte, thr_rec_raw)},
                "cost_ratio": {"ratio": dec["cost_ratio"], **operating_point(yte, cte, thr_cost)},
            },
            "cost_sensitivity_test": {
                str(r): {"threshold_from_validation": round(threshold_for_cost(yva, cva, r), 4),
                         **operating_point(yte, cte, threshold_for_cost(yva, cva, r))}
                for r in dec["cost_ratio_sensitivity"]
            },
            "bootstrap_95ci_test_at_recall_target": bootstrap_ci(yte, pte, thr_rec_raw, cfg["bootstrap_resamples"], seed),
        }

    # Slices and SHAP for the LightGBM model at its recall-target threshold.
    pte_lgbm = raw["lightgbm"][1]
    df = pd.DataFrame({
        "y": yte, "p": pte_lgbm,
        "age_band": age_band(slice_meta["age_years"]),
        "sex": sex_label(slice_meta["sex_f"], slice_meta["sex_m"]),
        "reporter_occupation": slice_meta["occp_cod"].replace("", "unknown").to_numpy(),
        "report_type": slice_meta["rept_cod"].replace("", "unknown").to_numpy(),
    })
    thr = thresholds["lightgbm"]["recall_target_raw_score"]
    slices = {c: slice_table(df, c, thr, cfg["slices"]["min_n"])
              for c in ["age_band", "sex", "reporter_occupation", "report_type"]}

    rng = np.random.default_rng(seed)
    s = rng.choice(len(Xte), size=min(cfg["shap_sample"], len(Xte)), replace=False)
    contrib = lgbm.predict(Xte.iloc[s].to_numpy(), pred_contrib=True)
    mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)
    shap_importance = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in zip(FEATURE_COLUMNS, mean_abs, strict=True)],
        key=lambda d: -d["mean_abs_shap"])

    # Save artefacts
    models = Path(models_dir)
    models.mkdir(parents=True, exist_ok=True)
    lgbm.save_model(str(models / "lightgbm.txt"))
    joblib.dump({"logistic_regression": lr, "lightgbm_isotonic": calibrators["lightgbm"],
                 "logistic_isotonic": calibrators["logistic_regression"], "features": FEATURE_COLUMNS,
                 "thresholds": thresholds}, models / "phase2_artifacts.joblib")

    limitations = [
        "Time-based split." if split_desc["time_validated"] else
        "NOT time-validated: one quarter of data; a random split does not measure performance on future reports.",
        "Calibration and thresholds are both fitted on validation; test is used once.",
        "Labels: FDA set includes OT (other serious). Results depend on this definition (see legacy label in Phase 0).",
        "Features are intake-time; n_reactions should be reviewed before production use.",
        "Logistic regression was not tuned; it is a reference point, not a tuned competitor.",
        "The final model is trained on train only, not refitted on train+validation.",
    ]
    report = {
        "split": split_desc,
        "features": FEATURE_COLUMNS,
        "label": LABEL,
        "lightgbm_tuning": tuning,
        "models": results,
        "prevalence_reference_test": round(float(yte.mean()), 4),
        "slices_test_lightgbm_recall_target": slices,
        "shap_importance_test_lightgbm": shap_importance,
        "limitations": limitations,
    }
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(reports_dir) / "phase2_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="data/gold/gold.parquet")
    ap.add_argument("--config", default="configs/phase2.yaml")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(args.gold, cfg, args.reports, args.models)
    print(json.dumps({"split": report["split"]["type"], "lightgbm_tuning": report["lightgbm_tuning"],
                      "models": {k: v["test_discrimination_calibrated"] for k, v in report["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
