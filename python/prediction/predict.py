
import os
import sys
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

PYTHON_DIR = os.path.join(BASE_DIR, "python")

if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)


# ============================================================
# LOAD MODELS
# ============================================================

logistic_model = joblib.load(
    os.path.join(MODEL_DIR, "logistic_regression_final.pkl")
)

random_forest_model = joblib.load(
    os.path.join(MODEL_DIR, "random_forest_final.pkl")
)

svm_model = joblib.load(
    os.path.join(MODEL_DIR, "svm_final.pkl")
)

ann_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "ann.keras")
)

dnn_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "dnn.keras")
)

label_encoder = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder_final.pkl")
)


# ============================================================
# LOAD SHAP EXPLAINER
# ============================================================

from explainability.shap_explainer import DiseaseSHAPExplainer

metadata = joblib.load(
    os.path.join(MODEL_DIR, "dl_metadata.pkl")
)

dl_features = metadata["features"]

background_df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "dataset",
        "processed",
        "cleaned_training.csv"
    )
)

background_data = background_df.reindex(
    columns=dl_features,
    fill_value=0
).iloc[:50].to_numpy(dtype=np.float32)


# Store explainers to avoid recreating them for every prediction
shap_explainers = {}


# ============================================================
# SHAP EXPLANATION FUNCTION
# ============================================================

def get_shap_explanation(
    model_name,
    model,
    input_data,
    predicted_index
):

    if model_name not in shap_explainers:

        shap_explainers[model_name] = DiseaseSHAPExplainer(
            model=model,
            background_data=background_data,
            feature_names=dl_features,
            output_dir=os.path.join(
                BASE_DIR,
                "outputs",
                "xai"
            )
        )

    explanation = shap_explainers[model_name].explain(
        input_data,
        predicted_class=predicted_index
    )

    return explanation["top_symptoms"]


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_disease(symptoms, model_name="logistic_regression"):

    # Convert symptoms dictionary to DataFrame
    input_df = pd.DataFrame([symptoms])

    # Use the exact feature order used during training
    expected_features = logistic_model.feature_names_in_

    input_df = input_df.reindex(
        columns=expected_features,
        fill_value=0
    )

    # --------------------------------------------------------
    # Traditional ML Models
    # --------------------------------------------------------

    if model_name == "logistic_regression":

        model = logistic_model

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        confidence = probabilities.max() * 100

        return {
            "model": "Logistic Regression",
            "disease": prediction,
            "confidence": round(float(confidence), 2)
        }


    elif model_name == "random_forest":

        model = random_forest_model

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        confidence = probabilities.max() * 100

        return {
            "model": "Random Forest",
            "disease": prediction,
            "confidence": round(float(confidence), 2)
        }


    elif model_name == "svm":

        model = svm_model

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        confidence = probabilities.max() * 100

        return {
            "model": "SVM",
            "disease": prediction,
            "confidence": round(float(confidence), 2)
        }


    # --------------------------------------------------------
    # ANN + SHAP
    # --------------------------------------------------------

    elif model_name == "ann":

        model_input = input_df.reindex(
            columns=dl_features,
            fill_value=0
        ).astype(np.float32)

        probabilities = ann_model.predict(
            model_input,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        prediction = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = probabilities[predicted_index] * 100

        explanation = get_shap_explanation(
            "ann",
            ann_model,
            model_input.to_numpy(),
            predicted_index
        )

        return {
            "model": "ANN",
            "disease": prediction,
            "confidence": round(float(confidence), 2),
            "explanation": explanation
        }


    # --------------------------------------------------------
    # DNN + SHAP
    # --------------------------------------------------------

    elif model_name == "dnn":

        model_input = input_df.reindex(
            columns=dl_features,
            fill_value=0
        ).astype(np.float32)

        probabilities = dnn_model.predict(
            model_input,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        prediction = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = probabilities[predicted_index] * 100

        explanation = get_shap_explanation(
            "dnn",
            dnn_model,
            model_input.to_numpy(),
            predicted_index
        )

        return {
            "model": "DNN",
            "disease": prediction,
            "confidence": round(float(confidence), 2),
            "explanation": explanation
        }


    else:

        raise ValueError(
            "Invalid model. Choose one of: "
            "logistic_regression, random_forest, svm, ann, dnn"
        )
