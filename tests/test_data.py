import pandas as pd

from faers_triage.data import deduplicate_cases


def demo(rows):
    return pd.DataFrame(rows, columns=["primaryid", "caseid", "caseversion"])


def test_keeps_highest_caseversion_per_case():
    out = deduplicate_cases(demo([("100", "A", "1"), ("101", "A", "2"), ("200", "B", "1")]))
    assert sorted(out["primaryid"]) == ["101", "200"]


def test_ties_on_version_break_to_highest_primaryid():
    out = deduplicate_cases(demo([("100", "A", "3"), ("105", "A", "3")]))
    assert out["primaryid"].tolist() == ["105"]


def test_numeric_not_lexical_version_ordering():
    # "10" must beat "9" even though "9" > "10" as strings.
    out = deduplicate_cases(demo([("1", "A", "9"), ("2", "A", "10")]))
    assert out["primaryid"].tolist() == ["2"]


def test_output_has_one_row_per_case():
    out = deduplicate_cases(demo([("1", "A", "1"), ("2", "A", "2"), ("3", "B", "1")]))
    assert out["caseid"].is_unique
