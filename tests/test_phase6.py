import fakeredis
import numpy as np
from fastapi.testclient import TestClient

from src.features.online_store import RedisFeatureStore
from src.monitoring.drift import calculate_psi
from src.serving.main import create_app


class MetricTestPredictor:
    model_version = "metrics-test"
    block_threshold = 0.8
    otp_threshold = 0.4

    def predict(self, features, explain=True):
        return 0.1, []


class NoopAuditLogger:
    def log_decision(self, tx, response):
        pass


def test_metrics_endpoint() -> None:
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        feature_store=RedisFeatureStore(redis_client),
        predictor=MetricTestPredictor(),
        redis_client=redis_client,
        audit_logger=NoopAuditLogger(),
    )
    payload = {
        "transaction_id": "metrics-test-1",
        "cc_num": "metrics-card",
        "merchant": "merchant",
        "category": "grocery",
        "amt": 21.0,
        "merch_lat": 26.9,
        "merch_long": 75.8,
        "unix_time": 1704110400,
    }
    with TestClient(app) as client:
        score_response = client.post("/score", json=payload)
        metrics_response = client.get("/metrics")
    assert score_response.status_code == 200
    assert metrics_response.status_code == 200
    assert "fraud_requests_total" in metrics_response.text


def test_psi_identical_and_shifted() -> None:
    expected = np.linspace(0.0, 1.0, 1000)
    identical_psi = calculate_psi(expected, expected.copy())
    shifted_psi = calculate_psi(expected, expected + 0.75)
    assert identical_psi < 0.01
    assert shifted_psi > 0.2
