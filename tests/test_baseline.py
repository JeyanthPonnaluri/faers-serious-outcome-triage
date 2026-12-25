import numpy as np
import pandas as pd

from faers_triage.baseline import best_f1_threshold, evaluate, split_60_20_20


def test_split_is_60_20_20_and_disjoint():
    n = 1000
    X = pd.DataFrame({"x": np.arange(n)})
    y = pd.Series(np.arange(n) % 4 == 0, dtype=int)
    (Xtr, _), (Xva, _), (Xte, _) = split_60_20_20(X, y)
    assert (len(Xtr), len(Xva), len(Xte)) == (600, 200, 200)
    assert not set(Xtr.index) & set(Xva.index)
    assert not set(Xtr.index) & set(Xte.index)
    assert not set(Xva.index) & set(Xte.index)


def test_best_threshold_separates_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = best_f1_threshold(y, p)
    assert 0.3 < t <= 0.7


def test_evaluate_counts_are_consistent():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.4, 0.6, 0.8])
    m = evaluate(y, p, 0.5)
    assert m["tp"] + m["fn"] == y.sum()
    assert m["tn"] + m["fp"] == (y == 0).sum()
    assert m["recall"] == round(m["tp"] / (m["tp"] + m["fn"]), 4)
