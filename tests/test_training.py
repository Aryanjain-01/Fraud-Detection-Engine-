import numpy as np

from src.training.evaluate import (
    evaluate_model,
    find_threshold_at_fpr,
    simulate_business_cost,
)


def test_find_threshold_at_fpr() -> None:
    y_true = np.array([0] * 99 + [1])
    y_prob = np.array([0.1] * 99 + [0.9])
    recall, threshold = find_threshold_at_fpr(y_true, y_prob, target_fpr=0.01)
    false_positive_rate = np.mean(y_prob[y_true == 0] >= threshold)
    assert false_positive_rate <= 0.01
    assert recall == 1.0
    assert threshold == 0.9


def test_simulate_business_cost() -> None:
    metrics = simulate_business_cost(
        y_true=[1, 1, 0, 0],
        y_prob=[0.9, 0.2, 0.8, 0.1],
        amounts=[100.0, 50.0, 20.0, 30.0],
        threshold=0.5,
        false_decline_cost=10.0,
    )
    assert metrics == {
        "fraud_prevented_amt": 100.0,
        "fraud_missed_amt": 50.0,
        "false_declines_count": 1,
        "total_business_loss": 60.0,
    }


def test_evaluate_model_keys() -> None:
    metrics = evaluate_model(
        y_true=[0, 0, 1, 1],
        y_prob=[0.1, 0.3, 0.6, 0.9],
        amounts=[10.0, 20.0, 30.0, 40.0],
        threshold=0.5,
    )
    required = {
        "pr_auc",
        "roc_auc",
        "recall_at_1pct_fpr",
        "precision_at_threshold",
        "recall_at_threshold",
        "fraud_prevented_amt",
        "fraud_missed_amt",
        "false_declines_count",
        "total_business_loss",
    }
    assert required <= metrics.keys()
    bounded_metrics = (
        "pr_auc",
        "roc_auc",
        "recall_at_1pct_fpr",
        "precision_at_threshold",
        "recall_at_threshold",
    )
    for key in bounded_metrics:
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["false_declines_count"] >= 0
