import numpy as np
import pandas as pd

from faers_triage.features import age_in_years, build_features


def test_age_units_convert_to_years():
    age = pd.Series(["30", "6", "24", "2"])
    cod = pd.Series(["YR", "MON", "MON", "DEC"])
    out = age_in_years(age, cod).tolist()
    assert out[0] == 30.0
    assert np.isclose(out[1], 0.5)
    assert np.isclose(out[2], 2.0)
    assert out[3] == 20.0


def test_implausible_or_unknown_age_is_nan():
    out = age_in_years(pd.Series(["150", "", "40"]), pd.Series(["YR", "YR", "XX"])).tolist()
    assert all(np.isnan(v) for v in out)


def test_counts_and_sex_features():
    demo = pd.DataFrame({
        "primaryid": ["1", "2"], "age": ["50", "70"], "age_cod": ["YR", "YR"], "sex": ["F", "UNK"],
    })
    drug = pd.DataFrame({
        "primaryid": ["1", "1", "1", "2"], "role_cod": ["PS", "SS", "C", "C"],
    })
    reac = pd.DataFrame({"primaryid": ["1", "1"]})
    f = build_features(demo, drug, reac)
    assert f.loc["1", "n_drugs"] == 3
    assert f.loc["1", "n_suspect"] == 2
    assert f.loc["1", "n_primary_suspect"] == 1
    assert f.loc["1", "n_reactions"] == 2
    assert f.loc["2", "n_reactions"] == 0  # no reaction rows -> 0, not NaN
    assert f.loc["1", "sex_f"] == 1 and f.loc["2", "sex_f"] == 0
    assert f.loc["2", "sex_m"] == 0  # UNK maps to neither
