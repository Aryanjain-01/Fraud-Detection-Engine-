"""Population Stability Index calculations for feature drift monitoring."""

import numpy as np


def calculate_psi(
    expected: np.ndarray, actual: np.ndarray, buckets: int = 10
) -> float:
    """Calculate PSI using quantile bins defined by the expected population."""
    expected_values = np.asarray(expected, dtype=float).ravel()
    actual_values = np.asarray(actual, dtype=float).ravel()
    expected_values = expected_values[np.isfinite(expected_values)]
    actual_values = actual_values[np.isfinite(actual_values)]
    if expected_values.size == 0 or actual_values.size == 0:
        raise ValueError("expected and actual distributions must contain finite values")
    if buckets < 1:
        raise ValueError("buckets must be at least 1")

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    quantile_edges = np.unique(np.quantile(expected_values, quantiles))
    if quantile_edges.size == 1:
        center = quantile_edges[0]
        width = max(abs(center) * 1e-6, 1e-6)
        edges = np.array([-np.inf, center - width, center + width, np.inf])
    elif quantile_edges.size == 2:
        midpoint = float(np.mean(quantile_edges))
        edges = np.array([-np.inf, midpoint, np.inf])
    else:
        edges = np.concatenate(([-np.inf], quantile_edges[1:-1], [np.inf]))

    expected_counts = np.histogram(expected_values, bins=edges)[0].astype(float)
    actual_counts = np.histogram(actual_values, bins=edges)[0].astype(float)
    epsilon = 1e-6
    expected_share = (expected_counts + epsilon) / (expected_counts.sum() + epsilon * len(expected_counts))
    actual_share = (actual_counts + epsilon) / (actual_counts.sum() + epsilon * len(actual_counts))
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def evaluate_drift(
    baseline_amts,
    live_amts,
    baseline_scores,
    live_scores,
) -> dict[str, float | str]:
    """Return amount and risk-score PSI values and the highest-severity status."""
    amt_psi = calculate_psi(baseline_amts, live_amts)
    risk_score_psi = calculate_psi(baseline_scores, live_scores)
    maximum_psi = max(amt_psi, risk_score_psi)
    if maximum_psi < 0.1:
        status = "OK"
    elif maximum_psi < 0.2:
        status = "WARNING"
    else:
        status = "CRITICAL_DRIFT"
    return {
        "amt_psi": amt_psi,
        "risk_score_psi": risk_score_psi,
        "status": status,
    }
