import fakeredis
from fastapi.testclient import TestClient

from src.features.online_store import RedisFeatureStore
from src.serving.main import create_app
from src.serving.schemas import ReasonCode


class StubPredictor:
    model_version = "test-model"
    block_threshold = 0.8
    otp_threshold = 0.4

    def predict(self, features, explain=True):
        score = 0.2
        reasons = []
        if explain:
            reasons = [
                ReasonCode(feature=f"feature_{index}", impact=0.1, description="test")
                for index in range(3)
            ]
        return score, reasons


def test_health_and_impossible_travel_score() -> None:
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        feature_store=RedisFeatureStore(redis_client),
        predictor=StubPredictor(),
        redis_client=redis_client,
    )
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_version": "test-model"}

    baseline = {
        "transaction_id": "tx-1",
        "cc_num": "card-1",
        "merchant": "merchant",
        "category": "grocery",
        "amt": 25.0,
        "merch_lat": 26.9124,
        "merch_long": 75.7873,
        "unix_time": 1704110400,
    }
    assert client.post("/score", json=baseline).status_code == 200
    impossible = {
        **baseline,
        "transaction_id": "tx-2",
        "merch_lat": 28.6139,
        "merch_long": 77.2090,
        "unix_time": 1704110580,
    }
    response = client.post("/score", json=impossible)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "BLOCK"
    assert body["triggered_rules"]
    assert body["triggered_rules"][0].startswith("IMPOSSIBLE_TRAVEL")
    assert len(body["reason_codes"]) == 3
