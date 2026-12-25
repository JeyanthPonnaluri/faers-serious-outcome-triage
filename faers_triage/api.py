"""Decision-support scoring API for the FAERS triage model.

Run locally:  uvicorn faers_triage.api:app --port 8000
Loads models from $MODEL_DIR (default: ./models). The response is decision support only:
it is not a clinical decision and must be reviewed by a qualified person.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from faers_triage.features import FEATURE_COLUMNS

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))


class Report(BaseModel):
    """Intake fields only. Outcome codes and report type are deliberately not accepted."""

    age_years: Optional[float] = Field(None, ge=0, le=120, description="Patient age in years; null if unknown")
    sex: Literal["F", "M", "UNK"] = "UNK"
    n_drugs: int = Field(..., ge=0, le=200, description="Drug rows reported for the case")
    n_suspect: int = Field(..., ge=0, le=200, description="PS + SS drugs")
    n_primary_suspect: int = Field(..., ge=0, le=200, description="PS drugs")
    n_reactions: int = Field(..., ge=0, le=500, description="Reaction terms reported")

    @model_validator(mode="after")
    def counts_consistent(self):
        if self.n_suspect > self.n_drugs:
            raise ValueError("n_suspect cannot exceed n_drugs")
        if self.n_primary_suspect > self.n_suspect:
            raise ValueError("n_primary_suspect cannot exceed n_suspect")
        return self


class Score(BaseModel):
    risk_score: float
    calibrated_probability: float
    flag_for_review: bool
    operating_point: str
    decision_support_only: bool = True
    model_version: str


class State:
    booster: lgb.Booster
    isotonic: object
    threshold_raw: float
    version: str


def load_state(model_dir=MODEL_DIR) -> State:
    model_dir = Path(model_dir)
    st = State()
    st.booster = lgb.Booster(model_file=str(model_dir / "lightgbm.txt"))
    artifacts = joblib.load(model_dir / "phase2_artifacts.joblib")
    st.isotonic = artifacts["lightgbm_isotonic"]
    st.threshold_raw = artifacts["thresholds"]["lightgbm"]["recall_target_raw_score"]
    st.features = artifacts["features"]
    digest = hashlib.sha256((model_dir / "lightgbm.txt").read_bytes()).hexdigest()[:12]
    st.version = f"lightgbm-isotonic-{digest}"
    return st


def to_features(r: Report) -> pd.DataFrame:
    row = {
        "age_years": np.nan if r.age_years is None else r.age_years,
        "sex_f": 1.0 if r.sex == "F" else 0.0,
        "sex_m": 1.0 if r.sex == "M" else 0.0,
        "n_drugs": float(r.n_drugs),
        "n_suspect": float(r.n_suspect),
        "n_primary_suspect": float(r.n_primary_suspect),
        "n_reactions": float(r.n_reactions),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def create_app(state: Optional[State] = None) -> FastAPI:
    app = FastAPI(title="FAERS triage (decision support)", version="0.3.0")
    holder: dict = {"state": state}

    def get_state() -> State:
        if holder["state"] is None:
            holder["state"] = load_state()
        return holder["state"]

    @app.get("/health")
    def health():
        try:
            st = get_state()
            return {"status": "ok", "model_version": st.version}
        except Exception as exc:  # model files missing or unreadable
            raise HTTPException(status_code=503, detail=f"model not loaded: {exc}") from exc

    @app.post("/score", response_model=Score)
    def score(report: Report):
        st = get_state()
        X = to_features(report)
        raw = float(st.booster.predict(X.to_numpy())[0])
        cal = float(st.isotonic.predict([raw])[0])
        return Score(
            risk_score=round(raw, 6),
            calibrated_probability=round(cal, 6),
            flag_for_review=raw >= st.threshold_raw,
            operating_point="recall_target_0.90 (validation)",
            model_version=st.version,
        )

    return app


app = create_app()
