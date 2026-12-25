# Scoring service only. Training and the pipeline are not in this image.
# Build requires trained artefacts in ./models (run `python -m faers_triage.modeling` first).
# Full image: LightGBM needs libgomp, which the slim image lacks.
FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/models
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY faers_triage/ faers_triage/
COPY models/ models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "faers_triage.api:app", "--host", "0.0.0.0", "--port", "8000"]
