"""Best-effort PostgreSQL audit logging for scoring decisions."""

import json
import logging
import os

import psycopg

logger = logging.getLogger(__name__)


class PostgresAuditLogger:
    """Persist scoring decisions without allowing database errors to fail scoring."""

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or os.getenv(
            "DATABASE_URL",
            "postgresql://fraud:fraud@localhost:5432/fraud_db",
        )

    def init_schema(self) -> None:
        """Create the audit table if the database is reachable."""
        statement = """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id SERIAL PRIMARY KEY,
                transaction_id TEXT,
                cc_num TEXT,
                merchant TEXT,
                category TEXT,
                amt DOUBLE PRECISION,
                decision TEXT,
                risk_score DOUBLE PRECISION,
                model_version TEXT,
                triggered_rules JSONB,
                reason_codes JSONB,
                latency_ms DOUBLE PRECISION,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """
        try:
            with psycopg.connect(self.database_url) as connection:
                connection.execute(statement)
                connection.execute("""
                    ALTER TABLE audit_logs
                    ADD COLUMN IF NOT EXISTS merch_lat double precision,
                    ADD COLUMN IF NOT EXISTS merch_long double precision
                """)
        except Exception:
            logger.warning("Unable to initialize PostgreSQL audit schema", exc_info=True)

    def log_decision(self, tx: dict, response: dict) -> None:
        """Insert a single decision; database failures are logged and suppressed."""
        statement = """
            INSERT INTO audit_logs (
                transaction_id, cc_num, merchant, category, amt, decision,
                risk_score, model_version, triggered_rules, reason_codes, latency_ms,
                merch_lat, merch_long
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s
            )
        """
        try:
            with psycopg.connect(self.database_url) as connection:
                connection.execute(
                    statement,
                    (
                        tx["transaction_id"],
                        tx["cc_num"],
                        tx["merchant"],
                        tx["category"],
                        tx["amt"],
                        response["decision"],
                        response["risk_score"],
                        response["model_version"],
                        json.dumps(response["triggered_rules"]),
                        json.dumps(response["reason_codes"]),
                        response["latency_ms"],
                        tx.get("merch_lat"),
                        tx.get("merch_long"),
                    ),
                )
        except Exception:
            logger.warning(
                "Unable to write PostgreSQL audit record for transaction %s",
                tx.get("transaction_id"),
                exc_info=True,
            )
