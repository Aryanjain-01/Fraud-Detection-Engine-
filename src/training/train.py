"""Train fraud classifiers, tune operating thresholds, and log to MLflow."""

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.training.evaluate import evaluate_model, find_threshold_at_fpr

NUMERIC_FEATURES = [
    "amt",
    "distance_from_last_tx_km",
    "time_since_last_tx_sec",
    "travel_speed_kmh",
    "tx_count_10m",
    "tx_count_1h",
    "user_avg_amt_30d",
    "amt_to_user_avg_30d",
    "hour_sin",
    "hour_cos",
    "is_night_tx",
]
CATEGORICAL_FEATURES = ["category"]
TARGET = "is_fraud"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    if scale_numeric:
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_transformer = SimpleImputer(strategy="median")

    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ]
    )

def train_and_log(
    model_name: str,
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict[str, Any],
) -> tuple[Pipeline, float, dict[str, float | int]]:
    """Fit a pipeline, tune threshold on validation, evaluate test, and log."""
    pipeline.fit(train_df[FEATURES], train_df[TARGET])
    val_probabilities = pipeline.predict_proba(val_df[FEATURES])[:, 1]
    best_recall, threshold = find_threshold_at_fpr(
        val_df[TARGET].to_numpy(), val_probabilities
    )
    test_probabilities = pipeline.predict_proba(test_df[FEATURES])[:, 1]
    metrics = evaluate_model(
        test_df[TARGET].to_numpy(),
        test_probabilities,
        test_df["amt"].to_numpy(),
        threshold,
    )
    mlflow.set_experiment("credit-card-fraud-engine")
    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_param("block_threshold", threshold)
        mlflow.log_param("validation_target_fpr", 0.01)
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.log_metric("validation_recall_at_1pct_fpr", best_recall)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    return pipeline, threshold, metrics


def main() -> None:
    """Train baseline and LightGBM models and export the production candidate."""
    data_dir = Path("data/processed")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    baseline = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=500),
            ),
        ]
    )
    train_and_log(
        "baseline_logistic_regression",
        baseline,
        train_df,
        val_df,
        test_df,
        {"class_weight": "balanced", "max_iter": 500, "scale_numeric": True},
    )

    positive_count = int(train_df[TARGET].sum())
    negative_count = len(train_df) - positive_count
    if positive_count == 0:
        raise ValueError("Training data must contain at least one fraud transaction")
    lightgbm_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": negative_count / positive_count,
        "random_state": 42,
        "n_jobs": -1,
    }
    production_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", LGBMClassifier(**lightgbm_params)),
        ]
    )
    trained_pipeline, block_threshold, test_metrics = train_and_log(
        "lightgbm_production_candidate",
        production_pipeline,
        train_df,
        val_df,
        test_df,
        lightgbm_params,
    )

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_pipeline, models_dir / "fraud_lgbm_pipeline.joblib")
    metadata = {
        "model_version": "1.0.0",
        "features": FEATURES,
        "block_threshold": block_threshold,
        "otp_threshold": round(block_threshold * 0.4, 5),
        "test_metrics": test_metrics,
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
