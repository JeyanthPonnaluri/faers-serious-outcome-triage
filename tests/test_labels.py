import pandas as pd

from faers_triage.labels import FDA_SERIOUS_CODES, LEGACY_SERIOUS_CODES, make_labels


def outc(rows):
    return pd.DataFrame(rows, columns=["primaryid", "outc_cod"])


def test_any_serious_code_marks_case_positive():
    labels = make_labels(outc([("1", "OT"), ("1", "NS_X"), ("2", "DE"), ("3", "RI")]))
    assert labels.to_dict() == {"1": 1, "2": 1, "3": 1}


def test_codes_are_case_and_whitespace_insensitive():
    labels = make_labels(outc([("1", " ho "), ("2", "lt")]))
    assert labels.to_dict() == {"1": 1, "2": 1}


def test_case_with_no_serious_code_is_zero():
    labels = make_labels(outc([("4", "XX")]))
    assert labels.to_dict() == {"4": 0}


def test_legacy_definition_is_a_subset_of_fda_definition():
    assert LEGACY_SERIOUS_CODES < FDA_SERIOUS_CODES
    rows = [("1", "OT"), ("2", "DE")]
    fda = make_labels(outc(rows), FDA_SERIOUS_CODES)
    legacy = make_labels(outc(rows), LEGACY_SERIOUS_CODES)
    assert fda.sum() >= legacy.sum()
    assert legacy.to_dict() == {"1": 0, "2": 1}
