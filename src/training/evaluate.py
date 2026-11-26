"""Threshold selection and business-cost evaluation for fraud models."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_threshold_at_fpr(
    y_true, y_prob, target_fpr: float = 0.01
) -> tuple[float, float]:
    """Choose the threshold with best recall at or below the target FPR."""
    false_positive_rates, true_positive_rates, thresholds = roc_curve(
        y_true, y_prob
    )
    eligible = np.flatnonzero(false_positive_rates <= target_fpr)
    if eligible.size == 0:
        return 0.0, 1.0
    best_index = eligible[np.argmax(true_positive_rates[eligible])]
    return float(true_positive_rates[best_index]), float(thresholds[best_index])


def simulate_business_cost(
    y_true,
    y_prob,
    amounts,
    threshold: float,
    false_decline_cost: float = 10.0,
) -> dict[str, float | int]:
    """Estimate prevented and missed fraud value and false-decline costs."""
    labels = np.asarray(y_true).astype(bool)
    blocked = np.asarray(y_prob) >= threshold
    transaction_amounts = np.asarray(amounts, dtype=float)
    if not (labels.shape == blocked.shape == transaction_amounts.shape):
        raise ValueError("y_true, y_prob, and amounts must have matching shapes")
    fraud_prevented_amt = float(transaction_amounts[labels & blocked].sum())
    fraud_missed_amt = float(transaction_amounts[labels & ~blocked].sum())
    false_declines_count = int((~labels & blocked).sum())
    total_business_loss = float(
        fraud_missed_amt + false_declines_count * false_decline_cost
    )
    return {
        "fraud_prevented_amt": fraud_prevented_amt,
        "fraud_missed_amt": fraud_missed_amt,
        "false_declines_count": false_declines_count,
        "total_business_loss": total_business_loss,
    }


def evaluate_model(y_true, y_prob, amounts, threshold: float) -> dict[str, float | int]:
    """Return ranking, operating-point, and business-cost metrics."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(y_prob, dtype=float)
    recall_at_1pct_fpr, _ = find_threshold_at_fpr(labels, probabilities, 0.01)
    predictions = probabilities >= threshold
    metrics: dict[str, float | int] = {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "recall_at_1pct_fpr": recall_at_1pct_fpr,
        "precision_at_threshold": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_at_threshold": float(
            recall_score(labels, predictions, zero_division=0)
        ),
    }
    metrics.update(simulate_business_cost(labels, probabilities, amounts, threshold))
    return metrics
