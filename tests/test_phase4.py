import fakeredis
from fastapi.testclient import TestClient

from src.features.online_store import RedisFeatureStore
from src.serving.main import create_app
from src.serving.schemas import TransactionRequest
from src.simulator.stream_replay import row_to_payload


class AuditRecorder:
    def __init__(self):
        self.records = []
        self.schema_initialized = False

    def init_schema(self):
        self.schema_initialized = True

    def log_decision(self, tx, response):
        self.records.append((tx, response))


class PredictorStub:
    model_version = "test-model"
    block_threshold = 0.8
    otp_threshold = 0.4

    def predict(self, features, explain=True):
        return 0.1, []


def test_score_schedules_audit_logging() -> None:
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    audit_logger = AuditRecorder()
    app = create_app(
        feature_store=RedisFeatureStore(redis_client),
        predictor=PredictorStub(),
        redis_client=redis_client,
        audit_logger=audit_logger,
    )
    payload = {
        "transaction_id": "audit-test-1",
        "cc_num": "card-audit",
        "merchant": "local merchant",
        "category": "grocery",
        "amt": 15.0,
        "merch_lat": 26.9,
        "merch_long": 75.8,
        "unix_time": 1704110400,
    }
    with TestClient(app) as client:
        response = client.post("/score", json=payload)
    assert response.status_code == 200
    assert audit_logger.schema_initialized
    assert len(audit_logger.records) == 1
    logged_tx, logged_response = audit_logger.records[0]
    assert logged_tx["transaction_id"] == payload["transaction_id"]
    assert logged_response["decision"] == "APPROVE"


def test_stream_replay_row_helper_returns_valid_request() -> None:
    row = {
        "cc_num": 123456789,
        "merchant": "merchant",
        "category": "grocery",
        "amt": 40.5,
        "merch_lat": 26.9,
        "merch_long": 75.8,
        "unix_time": 1704110400,
    }
    payload = row_to_payload(row, 12)
    assert isinstance(payload, TransactionRequest)
    assert payload.transaction_id == "sim_12"
    assert payload.cc_num == "123456789"
    assert payload.amt == 40.5
