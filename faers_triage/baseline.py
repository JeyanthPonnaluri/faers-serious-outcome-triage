"""Phase 0 baseline: prevalence model vs. logistic regression, on real FAERS data.

Split is stratified 60/20/20 (train/validation/test). The decision threshold is
chosen on validation only; the test set is scored once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from faers_triage.data import load_clean
from faers_triage.features import FEATURE_COLUMNS, build_features
from faers_triage.labels import FDA_SERIOUS_CODES, LEGACY_SERIOUS_CODES, make_labels

SEED = 42


def split_60_20_20(X: pd.DataFrame, y: pd.Series, seed: int = SEED):
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    prevalence = float(np.mean(y_true))
    return {
        "threshold": round(threshold, 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "pr_auc_lift_over_prevalence": round(float(average_precision_score(y_true, proba)) / prevalence, 3),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "flagged_share": round(float(pred.mean()), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_for_label(features: pd.DataFrame, labels: pd.Series) -> dict:
    y = labels.reindex(features.index).fillna(0).astype(int)
    X = features
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_60_20_20(X, y)

    models = {
        "prevalence": make_pipeline(DummyClassifier(strategy="prior")),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
    }
    results = {"n_cases": int(len(y)), "prevalence": round(float(y.mean()), 4), "models": {}}
    for name, model in models.items():
        model.fit(Xtr, ytr)  # fit on train only
        p_val = model.predict_proba(Xva)[:, 1]
        threshold = best_f1_threshold(yva.to_numpy(), p_val)  # chosen on validation
        p_test = model.predict_proba(Xte)[:, 1]
        results["models"][name] = evaluate(yte.to_numpy(), p_test, threshold)
    return results


def load_gold(path: str):
    """Features and labels from the gold Parquet produced by faers_triage.pipeline."""
    g = pd.read_parquet(path)
    g["primaryid"] = g["primaryid"].astype(str)
    g = g.set_index("primaryid").sort_index()  # sorted so results do not depend on file order
    return g[FEATURE_COLUMNS], g["label_fda"], g["label_legacy"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Datasets")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--quarter", default="25Q1")
    ap.add_argument("--gold", default=None, help="read features/labels from gold Parquet instead of raw files")
    args = ap.parse_args()

    if args.gold:
        features, label_fda, label_legacy = load_gold(args.gold)
        data_block = {"source": "gold parquet", "path": args.gold}
        out_name = "baseline_metrics_gold.json"
        label_sets = {"fda_serious": label_fda, "legacy_de_lt_ho": label_legacy}
    else:
        tables = load_clean(args.data_dir, args.quarter)
        features = build_features(tables["DEMO"], tables["DRUG"], tables["REAC"])
        data_block = {
            "source": "raw files", "quarter": args.quarter,
            "cases_after_dedup": int(len(tables["DEMO"])),
            "cases_with_no_outcome_rows": int((~tables["DEMO"]["primaryid"].isin(tables["OUTC"]["primaryid"])).sum()),
        }
        out_name = "baseline_metrics.json"
        label_sets = {
            "fda_serious": make_labels(tables["OUTC"], FDA_SERIOUS_CODES),
            "legacy_de_lt_ho": make_labels(tables["OUTC"], LEGACY_SERIOUS_CODES),
        }

    report = {
        "data": data_block,
        "label_definitions": {name: run_for_label(features, labels) for name, labels in label_sets.items()},
        "split": "stratified 60/20/20, seed 42",
        "threshold_rule": "max F1 on validation split, applied once to test",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / out_name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
