# Real-Time Credit Card Fraud Detection & Risk Scoring Engine

An end-to-end fraud scoring platform that combines point-in-time transaction features, a LightGBM classifier, and transparent hard rules.
It serves risk decisions through FastAPI, logs decisions asynchronously, and provides live operational monitoring.

## Live Syndicate Demo

**[Open the public dashboard](https://syndicate-fraud-demo.onrender.com/)**

Open **Transaction replay**, select **Global samples**, and click **Start demo** to watch synthetic purchases get scored on the globe. In **Cardholder**, select a mock card and check a sample purchase to see the decision and review guidance.

The public demo runs on Render’s free tier. The first visit after inactivity can take about a minute while the service wakes up. Synthetic purchase history resets when the service restarts.

## Architecture

```mermaid
flowchart LR
    Stream[Transaction Stream] --> API[FastAPI /score]
    API --> Redis[Redis Online Feature Store]
    API --> Rules[Hybrid Rule Engine]
    Redis --> Model[LightGBM Risk Model]
    Rules --> Model
    Model --> Explain[Conditional TreeSHAP]
    Explain --> Response[Risk Decision]
    Response --> Tasks[Async BackgroundTasks]
    Tasks --> Postgres[(PostgreSQL Audit Logs)]
    Postgres --> Monitor[Streamlit Live Monitor]
```

## Key Engineering Highlights

- **Leakage-free point-in-time features:** Per-card velocity and amount history use backward-looking `closed="left"` windows; the current transaction never contributes to its own features.
- **Offline/online parity:** Redis feature calculations are checked against the Phase 1 pandas implementation in `tests/test_parity.py`.
- **Business-aware operating point:** The block threshold is tuned on validation data to meet a 1% false-positive-rate target. Evaluation includes fraud value prevented and missed, false declines, and total estimated business loss.
- **Low-latency serving path:** Redis-backed feature computation and hard rules run on every request; TreeSHAP explanations are generated only for `BLOCK` and `STEP_UP_OTP` decisions. The scoring path is designed for sub-50 ms latency; observed latency depends on the host and data store.
- **Resilient audit trail:** PostgreSQL writes run through FastAPI `BackgroundTasks`. Audit failures are logged without failing the scoring response.

## Model Evaluation

Metrics below are from `models/model_metadata.json` and reflect the held-out test split. Threshold selection used the validation split.

| Metric | Test result |
| --- | ---: |
| Precision-recall AUC | 0.9041 |
| ROC AUC | 0.9981 |
| Recall at 1% FPR | 0.9611 |
| Precision at block threshold | 0.3787 |
| Recall at block threshold | 0.9602 |
| Fraud amount prevented | $592,260.76 |
| Fraud amount missed | $11,075.87 |
| False declines | 1,783 |
| Estimated total business loss | $28,905.87 |
| Tuned block threshold | 0.47875 |
| OTP threshold | 0.19150 |

The model artifact is kept out of Git. To run scoring from a fresh clone, put `fraud_lgbm_pipeline.joblib` and `model_metadata.json` in `models/`. The metadata currently reflects the checked local model.

## Quickstart

Start Redis, PostgreSQL, the API, and the dashboard:

```bash
docker compose up --build
```

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)
- Dashboard: [http://localhost:8501](http://localhost:8501)

The API container expects the trained files in `models/`. The dashboard becomes useful after audit events have been scored. Processed data is excluded from the image; run the simulator from the repository checkout after starting the stack:

```bash
python -m src.simulator.stream_replay --limit 200 --delay 0.05
```

Run the test suite:

```bash
pytest -v tests/
```

## Load Test & Observability

With the API running and `data/processed/test.parquet` available, run a concurrent benchmark:

```bash
python -m src.simulator.load_test --requests 500 --concurrency 20
```

The report includes success rate, throughput, client-side p50/p95/p99/max latency, and server-side p50/p95/p99 latency. Prometheus counters and scoring latency histograms are available at:

```text
http://localhost:8000/metrics
```

The Streamlit dashboard also reports amount and risk-score PSI against the validation split after at least 50 live audit rows are available.

## Project Structure

```text
.
├── dashboard/
│   └── app.py                 # Streamlit monitoring dashboard
├── data/                      # Local-only raw and processed datasets
├── models/                    # Local-only trained model and metadata
├── src/
│   ├── features/
│   │   ├── offline_features.py
│   │   └── online_store.py
│   ├── serving/
│   │   ├── audit_log.py
│   │   ├── main.py
│   │   ├── metrics.py
│   │   ├── predictor.py
│   │   └── rules.py
│   ├── simulator/
│   │   ├── load_test.py
│   │   └── stream_replay.py
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── drift.py
│   ├── monitoring/
│   │   └── drift.py
│   └── training/
│       ├── evaluate.py
│       └── train.py
├── tests/
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```
