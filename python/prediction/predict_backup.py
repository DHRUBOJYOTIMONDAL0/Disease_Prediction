import os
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
    # ANN
    # --------------------------------------------------------

    elif model_name == "ann":

        probabilities = ann_model.predict(
            input_df,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        prediction = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = probabilities[predicted_index] * 100

        return {
            "model": "ANN",
            "disease": prediction,
            "confidence": round(float(confidence), 2)
        }


    # --------------------------------------------------------
    # DNN
    # --------------------------------------------------------

    elif model_name == "dnn":

        probabilities = dnn_model.predict(
            input_df,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        prediction = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = probabilities[predicted_index] * 100

        return {
            "model": "DNN",
            "disease": prediction,
            "confidence": round(float(confidence), 2)
        }


    else:

        raise ValueError(
            "Invalid model. Choose one of: "
            "logistic_regression, random_forest, svm, ann, dnn"
        )