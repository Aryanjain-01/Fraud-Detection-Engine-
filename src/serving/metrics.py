"""Prometheus metrics for real-time fraud scoring."""

from prometheus_client import Counter, Histogram

fraud_requests_total = Counter(
    "fraud_requests_total",
    "Scoring requests by final decision",
    labelnames=("decision",),
)
fraud_scoring_latency_seconds = Histogram(
    "fraud_scoring_latency_seconds",
    "Time spent producing a scoring decision in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)
fraud_rule_triggers_total = Counter(
    "fraud_rule_triggers_total",
    "Hard rule triggers by rule name",
    labelnames=("rule",),
)
