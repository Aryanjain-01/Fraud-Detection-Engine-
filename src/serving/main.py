"""FastAPI application for real-time fraud risk scoring."""

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.features.online_store import RedisFeatureStore
from src.serving.audit_log import PostgresAuditLogger
from src.serving.metrics import (
    fraud_requests_total,
    fraud_rule_triggers_total,
    fraud_scoring_latency_seconds,
)
from src.serving.predictor import FraudPredictor
from src.serving.rules import evaluate_hard_rules
from src.serving.schemas import ScoreResponse, TransactionRequest


def create_app(
    feature_store=None, predictor=None, redis_client=None, audit_logger=None
) -> FastAPI:
    """Create the API with optional Redis and model dependencies for testing."""
    decision_logger = audit_logger or PostgresAuditLogger()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger = application.state.audit_logger
        if hasattr(logger, "init_schema"):
            logger.init_schema()
        yield

    application = FastAPI(
        title="Credit Card Fraud Scoring API", version="1.0.0", lifespan=lifespan
    )
    redis_url = os.getenv("REDIS_URL") or (
        f"redis://{os.getenv('REDIS_HOST', 'localhost')}:"
        f"{os.getenv('REDIS_PORT', '6379')}/0"
    )
    client = redis_client or redis.Redis.from_url(redis_url, decode_responses=True)
    application.state.redis_client = client
    application.state.feature_store = (
        feature_store if feature_store is not None else RedisFeatureStore(client)
    )
    application.state.predictor = predictor
    application.state.audit_logger = decision_logger

    def get_predictor(application_request: Request):
        if application_request.app.state.predictor is None:
            application_request.app.state.predictor = FraudPredictor(
                os.getenv("MODEL_DIR", "models")
            )
        return application_request.app.state.predictor

    @application.get("/health")
    def health(request: Request):
        model = get_predictor(request)
        try:
            request.app.state.redis_client.ping()
        except Exception as error:  # pragma: no cover - network dependent
            raise HTTPException(status_code=503, detail="Redis unavailable") from error
        return {"status": "ok", "model_version": model.model_version}

    @application.get("/metrics")
    def metrics() -> Response:
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @application.post("/score", response_model=ScoreResponse)
    def score(
        transaction: TransactionRequest,
        background_tasks: BackgroundTasks,
        request: Request,
    ) -> ScoreResponse:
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
        fraud_requests_total.labels(decision=decision).inc()
        fraud_scoring_latency_seconds.observe(latency_ms / 1000.0)
        for rule in triggered_rules:
            rule_name = rule.split(" (", maxsplit=1)[0]
            fraud_rule_triggers_total.labels(rule=rule_name).inc()
        response = ScoreResponse(
            transaction_id=transaction.transaction_id,
            decision=decision,
            risk_score=risk_score,
            model_version=model.model_version,
            triggered_rules=triggered_rules,
            reason_codes=reason_codes,
            latency_ms=latency_ms,
        )
        background_tasks.add_task(
            request.app.state.audit_logger.log_decision,
            tx,
            response.model_dump(),
        )
        return response

    return application


app = create_app()
