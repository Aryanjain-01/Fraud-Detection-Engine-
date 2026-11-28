"""FastAPI application for real-time fraud risk scoring."""

import os
import time

import redis
from fastapi import FastAPI, HTTPException, Request

from src.features.online_store import RedisFeatureStore
from src.serving.predictor import FraudPredictor
from src.serving.rules import evaluate_hard_rules
from src.serving.schemas import ScoreResponse, TransactionRequest


def create_app(feature_store=None, predictor=None, redis_client=None) -> FastAPI:
    """Create the API with optional Redis and model dependencies for testing."""
    application = FastAPI(title="Credit Card Fraud Scoring API", version="1.0.0")
    client = redis_client or redis.Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True
    )
    application.state.redis_client = client
    application.state.feature_store = feature_store or RedisFeatureStore(client)
    application.state.predictor = predictor

    def get_predictor(application_request: Request):
        if application_request.app.state.predictor is None:
            application_request.app.state.predictor = FraudPredictor()
        return application_request.app.state.predictor

    @application.get("/health")
    def health(request: Request):
        model = get_predictor(request)
        try:
            request.app.state.redis_client.ping()
        except Exception as error:  # pragma: no cover - network dependent
            raise HTTPException(status_code=503, detail="Redis unavailable") from error
        return {"status": "ok", "model_version": model.model_version}

    @application.post("/score", response_model=ScoreResponse)
    def score(transaction: TransactionRequest, request: Request) -> ScoreResponse:
        started = time.perf_counter()
        model = get_predictor(request)
        tx = transaction.model_dump()
        features = request.app.state.feature_store.compute_and_update_features(tx)
        triggered_rules = evaluate_hard_rules(tx, features)
        risk_score, _ = model.predict(features, explain=False)
        if triggered_rules or risk_score >= model.block_threshold:
            decision = "BLOCK"
            _, reason_codes = model.predict(features, explain=True)
        elif risk_score >= model.otp_threshold:
            decision = "STEP_UP_OTP"
            _, reason_codes = model.predict(features, explain=True)
        else:
            decision = "APPROVE"
            reason_codes = []
        latency_ms = (time.perf_counter() - started) * 1000.0
        return ScoreResponse(
            transaction_id=transaction.transaction_id,
            decision=decision,
            risk_score=risk_score,
            model_version=model.model_version,
            triggered_rules=triggered_rules,
            reason_codes=reason_codes,
            latency_ms=latency_ms,
        )

    return application


app = create_app()
