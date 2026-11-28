"""Model loading and TreeSHAP reason-code generation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from joblib import load

from src.serving.schemas import ReasonCode


class FraudPredictor:
    """Load the production pipeline and explain positive fraud predictions."""

    def __init__(self, model_dir: str | Path = "models"):
        model_path = Path(model_dir)
        self.pipeline = load(model_path / "fraud_lgbm_pipeline.joblib")
        self.metadata = json.loads(
            (model_path / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.model_version = str(self.metadata["model_version"])
        self.block_threshold = float(self.metadata["block_threshold"])
        self.otp_threshold = float(self.metadata["otp_threshold"])
        self.explainer = shap.TreeExplainer(
            self.pipeline.named_steps["classifier"]
        )

    def _transformed_row(self, features: dict):
        row = pd.DataFrame([features])
        preprocessor = self.pipeline.named_steps["preprocessor"]
        transformed = preprocessor.transform(row)
        names = preprocessor.get_feature_names_out()
        return transformed, names

    def predict(
        self, features: dict, explain: bool = True
    ) -> tuple[float, list[ReasonCode]]:
        """Return fraud probability and up to three largest TreeSHAP impacts."""
        row = pd.DataFrame([features])
        risk_score = float(self.pipeline.predict_proba(row)[0, 1])
        if not explain:
            return risk_score, []

        transformed, feature_names = self._transformed_row(features)
        values = self.explainer.shap_values(transformed)
        if isinstance(values, list):
            impacts = np.asarray(values[-1])[0]
        else:
            impacts = np.asarray(values)
            if impacts.ndim == 3:
                impacts = impacts[0, :, -1]
            elif impacts.ndim == 2:
                impacts = impacts[0]
        top_indices = np.argsort(np.abs(impacts))[::-1][:3]
        reasons = []
        for index in top_indices:
            feature_name = str(feature_names[index])
            clean_name = feature_name.removeprefix("num__").removeprefix("cat__")
            impact = float(impacts[index])
            direction = "increased" if impact >= 0 else "decreased"
            reasons.append(
                ReasonCode(
                    feature=clean_name,
                    impact=impact,
                    description=f"{clean_name} {direction} the fraud prediction.",
                )
            )
        return risk_score, reasons
