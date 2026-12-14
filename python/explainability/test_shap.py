
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import shap
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

DATASET_PATH = (
    ROOT / "dataset" / "processed" / "cleaned_training.csv"
)

MODEL_DIR = ROOT / "models"

METADATA_PATH = MODEL_DIR / "dl_metadata.pkl"

OUTPUT_DIR = ROOT / "outputs" / "xai"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = ["ann", "dnn"]

BACKGROUND_SIZE = 50

TOP_FEATURES = 10

SHAP_NSAMPLES = 200

RANDOM_STATE = 42


# ============================================================
# 2. SHAP OUTPUT NORMALIZATION
# ============================================================

def get_shap_values(explainer, patient):
    """
    Calculate SHAP values using NumPy input.

    Expected final output:
        (features, classes)
    """

    values = explainer.shap_values(
        patient,
        nsamples=SHAP_NSAMPLES,
        rseed=RANDOM_STATE
    )

    # Handle older SHAP versions that return a list
    if isinstance(values, list):

        normalized = []

        for item in values:

            item = np.asarray(item)

            if item.ndim == 3 and item.shape[-1] == 1:
                item = item[..., 0]

            normalized.append(item)

        values = np.stack(normalized, axis=-1)

    values = np.asarray(values)

    values = np.squeeze(values)

    if values.ndim == 2:
        return values

    if values.ndim == 1:
        return values.reshape(-1, 1)

    raise ValueError(
        "Unexpected SHAP output dimensions: "
        f"{values.shape}"
    )


# ============================================================
# 3. CREATE SHAP EXPLANATION
# ============================================================

def test_model(model_name, model, x, features, encoder):

    print("\n" + "=" * 65)
    print(f"SHAP EXPLANATION: {model_name.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Prepare background dataset
    # --------------------------------------------------------

    print("\nPreparing background data...")

    background_source = x.iloc[1:] if len(x) > 1 else x

    background = background_source.sample(
        n=min(BACKGROUND_SIZE, len(background_source)),
        random_state=RANDOM_STATE
    ).to_numpy(dtype=np.float32)

    # Select one actual dataset record
    patient = x.iloc[[0]].to_numpy(dtype=np.float32)

    print("Background shape:", background.shape)
    print("Patient shape:", patient.shape)

    # SHAP GradientExplainer receives NumPy arrays.

    # --------------------------------------------------------
    # B. Create GradientExplainer
    # --------------------------------------------------------

    print("\nInitializing GradientExplainer...")

    explainer = shap.GradientExplainer(
        model,
        background
    )

    # --------------------------------------------------------
    # C. Calculate SHAP values
    # --------------------------------------------------------

    print("Calculating SHAP values...")

    shap_values = get_shap_values(
        explainer,
        patient
    )

    # --------------------------------------------------------
    # D. Predict disease
    # --------------------------------------------------------

    print("\nPredicting disease...")

    patient_tensor = tf.convert_to_tensor(
        patient,
        dtype=tf.float32
    )

    probabilities = model(
        patient_tensor,
        training=False
    ).numpy()[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    disease_name = encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(
        probabilities[predicted_index]
    )

    # --------------------------------------------------------
    # E. Validate dimensions
    # --------------------------------------------------------

    expected_features = len(features)

    expected_classes = len(encoder.classes_)

    if shap_values.shape != (
        expected_features,
        expected_classes
    ):
        raise ValueError(
            f"Unexpected SHAP shape: {shap_values.shape}. "
            f"Expected: ({expected_features}, "
            f"{expected_classes})"
        )

    if len(probabilities) != expected_classes:
        raise ValueError(
            "Model output classes do not match "
            "the label encoder."
        )

    # --------------------------------------------------------
    # F. Select predicted disease class
    # --------------------------------------------------------

    class_values = shap_values[:, predicted_index]

    print("\nMODEL RESULTS")
    print("-" * 65)

    print("Model:", model_name.upper())
    print("Predicted disease:", disease_name)

    print(
        f"Prediction confidence: {confidence * 100:.2f}%"
    )

    print("Predicted class index:", predicted_index)
    print("SHAP feature count:", len(class_values))

    # --------------------------------------------------------
    # G. Rank all symptom features
    # --------------------------------------------------------

    ranked_indices = np.argsort(
        np.abs(class_values)
    )[::-1][:TOP_FEATURES]

    print("\nTOP 10 SHAP CONTRIBUTIONS")
    print("-" * 65)

    print(
        f"{'Symptom':35} "
        f"{'Status':10} "
        f"{'SHAP Value':15} "
        f"Direction"
    )

    print("-" * 85)

    for index in ranked_indices:

        symptom = str(features[index]).strip()

        status = (
            "Present"
            if patient[0, index] == 1
            else "Absent"
        )

        contribution = float(
            class_values[index]
        )

        if contribution > 0:
            direction = "Positive"

        elif contribution < 0:
            direction = "Negative"

        else:
            direction = "Zero"

        print(
            f"{symptom[:34]:35} "
            f"{status:10} "
            f"{contribution:15.6f} "
            f"{direction}"
        )

    # --------------------------------------------------------
    # H. Prepare visualization data
    # --------------------------------------------------------

    plot_names = []

    plot_values = []

    for index in ranked_indices:

        symptom = str(features[index]).strip()

        status = (
            "Present"
            if patient[0, index] == 1
            else "Absent"
        )

        plot_names.append(
            f"{symptom} ({status})"
        )

        plot_values.append(
            float(class_values[index])
        )

    # Green = positive contribution
    # Red = negative contribution

    plot_colors = [
        "seagreen" if value >= 0 else "indianred"
        for value in plot_values
    ]

    # Reverse for horizontal bar chart ordering

    plot_names = plot_names[::-1]
    plot_values = plot_values[::-1]
    plot_colors = plot_colors[::-1]

    # --------------------------------------------------------
    # I. Generate SHAP chart
    # --------------------------------------------------------

    print("\nGenerating visualization...")

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.barh(
        plot_names,
        plot_values,
        color=plot_colors,
        edgecolor="black",
        linewidth=0.4
    )

    ax.axvline(
        x=0,
        color="black",
        linewidth=1
    )

    ax.set_title(
        f"{model_name.upper()} - SHAP Explanation\n"
        f"Predicted Disease: {disease_name}",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "SHAP Value",
        fontsize=12
    )

    ax.set_ylabel(
        "Symptoms",
        fontsize=12
    )

    ax.tick_params(
        axis="both",
        labelsize=10
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    # Legend

    legend_items = [
        Patch(
            facecolor="seagreen",
            label="Positive contribution"
        ),
        Patch(
            facecolor="indianred",
            label="Negative contribution"
        )
    ]

    ax.legend(
        handles=legend_items,
        loc="best",
        fontsize=9
    )

    fig.tight_layout()

    # --------------------------------------------------------
    # J. Save visualization
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR /
        f"{model_name}_individual_shap.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("\nVisualization successfully saved:")
    print(output_file)

    print("\nSHAP output shape:", shap_values.shape)

    # --------------------------------------------------------
    # K. Return explanation results
    # --------------------------------------------------------

    return {
        "model": model_name,
        "disease": str(disease_name),
        "confidence": confidence,
        "predicted_class": predicted_index,
        "shap_values": shap_values,
        "top_features": [
            {
                "symptom": str(features[index]),
                "present": bool(patient[0, index] == 1),
                "shap_value": float(class_values[index])
            }
            for index in ranked_indices
        ]
    }


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print(
        "DISEASE PREDICTION "
        "USING DEEP LEARNING"
    )

    print("EXPLAINABLE AI - SHAP ANALYSIS")

    print("=" * 65)

    # --------------------------------------------------------
    # A. Load processed dataset
    # --------------------------------------------------------

    print("\n[1/3] Loading dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    # Load saved feature names and label encoder
    metadata = joblib.load(METADATA_PATH)

    features = metadata["features"]
    encoder = metadata["label_encoder"]

    # Validate dataset columns
    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing dataset features: {missing_features}"
        )

    if "prognosis" not in df.columns:
        raise ValueError(
            "Target column 'prognosis' not found."
        )

    # Prepare feature data using saved feature order
    x = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0).astype(int)

    # Validate disease labels against saved encoder
    dataset_classes = set(
        df["prognosis"].astype(str).unique()
    )

    encoder_classes = set(
        encoder.classes_
    )

    if dataset_classes != encoder_classes:
        raise ValueError(
            "Dataset disease labels do not match "
            "the saved label encoder."
        )

    print("Dataset records:", len(x))
    print("Number of symptoms:", len(features))
    print("Number of disease classes:", len(encoder.classes_))

    if len(features) != len(set(features)):
        raise ValueError(
            "Duplicate feature names detected."
        )

    # --------------------------------------------------------
    # B. Load and validate ANN / DNN
    # --------------------------------------------------------

    print("\n[2/3] Loading trained models...")

    results = []

    for model_name in MODEL_NAMES:

        model_path = MODEL_DIR / f"{model_name}.keras"

        print("\nLoading:", model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = tf.keras.models.load_model(
            model_path
        )

        model_input_features = model.input_shape[-1]

        model_output_classes = model.output_shape[-1]

        if model_input_features != len(features):
            raise ValueError(
                f"{model_name.upper()} input mismatch. "
                f"Model expects {model_input_features} features, "
                f"metadata has {len(features)}."
            )

        if model_output_classes != len(encoder.classes_):
            raise ValueError(
                f"{model_name.upper()} output mismatch. "
                f"Model outputs {model_output_classes} classes, "
                f"encoder has {len(encoder.classes_)}."
            )

        # Generate SHAP explanation

        result = test_model(
            model_name,
            model,
            x,
            features,
            encoder
        )

        results.append(result)

        print(
            f"\n{model_name.upper()} explanation completed."
        )

    # --------------------------------------------------------
    # C. Final summary
    # --------------------------------------------------------

    print("\n[3/3] FINAL RESULTS")

    print("=" * 65)

    for result in results:

        print(
            f"\nModel: {result['model'].upper()}"
        )

        print(
            f"Disease: {result['disease']}"
        )

        print(
            f"Confidence: "
            f"{result['confidence'] * 100:.2f}%"
        )

    print("\nGENERATED VISUALIZATIONS")

    print(
        OUTPUT_DIR / "ann_individual_shap.png"
    )

    print(
        OUTPUT_DIR / "dnn_individual_shap.png"
    )

    print("\nALL SHAP TESTS COMPLETED.")

    print("=" * 65)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
