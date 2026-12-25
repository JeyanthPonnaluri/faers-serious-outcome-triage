"""Airflow DAG: raw FAERS quarter -> gold Parquet (quality-gated) -> modelling.

Thin wrapper only: the logic lives in faers_triage.pipeline and faers_triage.modeling.
Triggered manually when a new FAERS quarter is published (no schedule: releases are quarterly and
the time split needs at least three quarters before results mean anything).

Environment:
  FAERS_ROOT   project root (default: parent of this file's dags/ folder)
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from airflow.sdk import dag, task

ROOT = Path(os.environ.get("FAERS_ROOT", Path(__file__).resolve().parent.parent))


@dag(
    dag_id="faers_triage",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 1},
    tags=["faers", "ml"],
    doc_md=__doc__,
)
def faers_triage():
    @task
    def build_data() -> str:
        import yaml

        from faers_triage.pipeline import run_pipeline

        cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text())
        manifest = run_pipeline(
            raw_dir=ROOT / "Datasets",
            data_dir=ROOT / "data",
            reports_dir=ROOT / "reports",
            quarters=cfg["quarters"],
            quality_cfg=cfg["quality"],
        )
        return manifest["quality_status"]

    @task(execution_timeout=None)
    def train_model(quality_status: str) -> dict:
        import yaml

        from faers_triage.modeling import run

        if quality_status != "pass":
            raise RuntimeError(f"quality status is {quality_status!r}; not training")
        cfg = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text())
        report = run(str(ROOT / "data" / "gold" / "gold.parquet"), cfg,
                     str(ROOT / "reports"), str(ROOT / "models"))
        return {"split": report["split"]["type"], "time_validated": report["split"]["time_validated"]}

    train_model(build_data())


faers_triage()
