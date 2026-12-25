"""Evaluation helpers: discrimination, calibration, threshold selection, operating points, bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def discrimination(y, p) -> dict:
    y = np.asarray(y)
    prev = float(y.mean())
    pr = float(average_precision_score(y, p))
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(pr, 4),
        "pr_auc_lift": round(pr / prev, 3),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "prevalence": round(prev, 4),
    }


def threshold_for_recall(y, p, target: float) -> float:
    """Highest threshold whose recall is at least `target` (flags as few cases as possible)."""
    _, rec, thr = precision_recall_curve(y, p)
    ok = np.flatnonzero(rec[:-1] >= target)
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def threshold_for_cost(y, p, ratio: float, grid=None) -> float:
    """Threshold minimising FN * ratio + FP."""
    y, p = np.asarray(y).astype(bool), np.asarray(p)
    grid = np.linspace(0.001, 0.999, 999) if grid is None else grid
    best_t, best_cost = None, np.inf
    for t in grid:
        pred = p >= t
        cost = np.sum(~pred & y) * ratio + np.sum(pred & ~y)
        if cost < best_cost:
            best_cost, best_t = cost, t
    return float(best_t)


def operating_point(y, p, thr: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": round(float(thr), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "flagged_share": round(float(pred.mean()), 4),
        "fn": int(fn), "fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def bootstrap_ci(y, p, thr: float, n: int = 300, seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs on the test set for the operating-point and discrimination metrics."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    draws: dict[str, list] = {"pr_auc": [], "roc_auc": [], "recall": [], "precision": [], "flagged_share": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yb, pb = y[i], p[i]
        if yb.min() == yb.max():
            continue
        op = operating_point(yb, pb, thr)
        draws["pr_auc"].append(average_precision_score(yb, pb))
        draws["roc_auc"].append(roc_auc_score(yb, pb))
        draws["recall"].append(op["recall"])
        draws["precision"].append(op["precision"])
        draws["flagged_share"].append(op["flagged_share"])
    out = {}
    for k, v in draws.items():
        lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
        out[k] = {"low": round(float(lo), 4), "high": round(float(hi), 4), "n_resamples": len(v)}
    return out
