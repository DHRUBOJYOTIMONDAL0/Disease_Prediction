
import os
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class DiseaseSHAPExplainer:
    """
    SHAP-based explainability for ANN and DNN
    disease prediction models.
    """

    def __init__(
        self,
        model,
        background_data,
        feature_names,
        output_dir="outputs/xai"
    ):
        self.model = model
        self.feature_names = list(feature_names)

        self.background_data = np.asarray(
            background_data,
            dtype=np.float32
        )

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if self.background_data.ndim != 2:
            raise ValueError(
                "Background data must be a 2D array."
            )

        if self.background_data.shape[1] != len(
            self.feature_names
        ):
            raise ValueError(
                "Feature count does not match background data."
            )

        if len(self.background_data) == 0:
            raise ValueError("Background data is empty.")

        # Use a representative background sample.
        self.background_data = self.background_data[
            :min(100, len(self.background_data))
        ]

        self.explainer = shap.GradientExplainer(
            self.model,
            self.background_data
        )

    def explain(self, patient_data, predicted_class=None):
        """
        Explain one patient's prediction.
        """

        patient_data = np.asarray(
            patient_data,
            dtype=np.float32
        )

        if patient_data.ndim == 1:
            patient_data = patient_data.reshape(1, -1)

        if patient_data.shape != (1, len(self.feature_names)):
            raise ValueError(
                "Patient input must contain exactly "
                f"{len(self.feature_names)} features."
            )

        # Get model prediction.
        probabilities = self.model.predict(
            patient_data,
            verbose=0
        )[0]

        if predicted_class is None:
            predicted_class = int(
                np.argmax(probabilities)
            )

        # Calculate SHAP values.
        shap_values = self.explainer.shap_values(
            patient_data
        )

        # Support multi-output model explanations.
        if isinstance(shap_values, list):
            class_values = shap_values[predicted_class][0]
        else:
            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                class_values = shap_values[
                    0, :, predicted_class
                ]
            elif shap_values.ndim == 2:
                class_values = shap_values[0]
            else:
                raise ValueError(
                    f"Unexpected SHAP shape: {shap_values.shape}"
                )

        # Build feature contribution results.
        contributions = []

        for index, feature in enumerate(self.feature_names):

            value = float(class_values[index])

            if patient_data[0, index] == 1:
                contributions.append({
                    "symptom": feature,
                    "input_value": 1,
                    "shap_value": value,
                    "influence": (
                        "positive" if value > 0 else
                        "negative" if value < 0 else
                        "neutral"
                    )
                })

        contributions.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True
        )

        return {
            "predicted_class_index": int(predicted_class),
            "model_probability": float(
                probabilities[predicted_class]
            ),
            "top_symptoms": contributions[:10],
            "all_contributions": contributions
        }

    def plot_explanation(
        self,
        patient_data,
        predicted_class,
        disease_name,
        filename="individual_explanation.png"
    ):
        """
        Generate an individual SHAP waterfall plot.
        """

        patient_data = np.asarray(
            patient_data,
            dtype=np.float32
        )

        if patient_data.ndim == 1:
            patient_data = patient_data.reshape(1, -1)

        shap_values = self.explainer.shap_values(
            patient_data
        )

        if isinstance(shap_values, list):
            class_values = shap_values[predicted_class][0]
        else:
            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                class_values = shap_values[
                    0, :, predicted_class
                ]
            elif shap_values.ndim == 2:
                class_values = shap_values[0]
            else:
                raise ValueError(
                    f"Unexpected SHAP shape: {shap_values.shape}"
                )

        # Display only selected symptoms.
        active_indices = np.where(
            patient_data[0] == 1
        )[0]

        if len(active_indices) == 0:
            raise ValueError(
                "No active symptoms found."
            )

        selected_values = class_values[active_indices]

        explanation = shap.Explanation(
            values=selected_values,
            base_values=float(
                np.mean(self.model.predict(
                    self.background_data,
                    verbose=0
                )[:, predicted_class])
            ),
            data=patient_data[0, active_indices],
            feature_names=[
                self.feature_names[i]
                for i in active_indices
            ]
        )

        plt.figure(figsize=(10, 7))

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        plt.title(
            f"SHAP Explanation - {disease_name}"
        )

        plt.tight_layout()

        output_path = self.output_dir / filename

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        return str(output_path)
