# Plan to move the project from 6.8 to 8+

| Item | Status | Needs from user |
|---|---|---|
| Working Airflow scheduler run | Blocked in this sandbox: the task client's execution-API call fails (validation error), so the DAG cannot run through Airflow's harness. The two task functions run correctly when called directly. Fix needs a running Airflow API server and scheduler here. | Nothing; I can attempt the API-server setup next. |
| Green CI run | Workflow file ready. Needs a GitHub repo to run on push. | Repo name and approval to push. |
| Docker image build | Blocked: Docker Hub is refused by the agent proxy. | Allow registry-1.docker.io under Settings > Capabilities on claude.ai. |
| Stronger feature set | Tested reporter occupation: large gain, but a reporting-channel proxy, so rejected. See reports/feature_ablation_time_split.md. | A different data source, or a decision to accept the current feature limit. |
| Documented plan | This file. | None. |

Also open: the unknown-sex recall gap (reports/unknown_sex_investigation.md) needs a fairness and policy decision before any group-specific threshold.
