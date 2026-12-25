import pytest
from fastapi.testclient import TestClient

from faers_triage.api import create_app, load_state

MODEL_DIR = "models"
have_models = all(__import__("os").path.exists(f"{MODEL_DIR}/{f}") for f in ("lightgbm.txt", "phase2_artifacts.joblib"))
needs_models = pytest.mark.skipif(not have_models, reason="trained models not present (gitignored)")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(load_state(MODEL_DIR))) if have_models else None


VALID = {"age_years": 70, "sex": "F", "n_drugs": 6, "n_suspect": 2, "n_primary_suspect": 1, "n_reactions": 3}


@needs_models
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@needs_models
def test_score_returns_probability_and_flag(client):
    r = client.post("/score", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["calibrated_probability"] <= 1.0
    assert isinstance(body["flag_for_review"], bool)
    assert body["decision_support_only"] is True


@needs_models
def test_unknown_age_is_accepted(client):
    r = client.post("/score", json={**VALID, "age_years": None})
    assert r.status_code == 200


@needs_models
def test_more_drugs_does_not_lower_risk_for_same_profile(client):
    low = client.post("/score", json={**VALID, "n_drugs": 1, "n_suspect": 1, "n_primary_suspect": 1}).json()
    high = client.post("/score", json={**VALID, "n_drugs": 12, "n_suspect": 1, "n_primary_suspect": 1}).json()
    assert high["risk_score"] >= low["risk_score"]


def test_rejects_inconsistent_counts_without_model():
    import pydantic

    from faers_triage.api import Report
    with pytest.raises(pydantic.ValidationError):
        Report(**{**VALID, "n_suspect": 9, "n_drugs": 2})
    with pytest.raises(pydantic.ValidationError):
        Report(**{**VALID, "sex": "X"})
    with pytest.raises(pydantic.ValidationError):
        Report(**{**VALID, "age_years": 150})


def test_outcome_fields_are_not_accepted():
    from faers_triage.api import Report
    r = Report(**{**VALID, "outc_cod": "DE", "rept_cod": "EXP"})
    assert not hasattr(r, "rept_cod") and not hasattr(r, "outc_cod")
