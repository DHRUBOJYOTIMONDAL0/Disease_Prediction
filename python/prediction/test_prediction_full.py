import os
import pandas as pd
from predict import predict_disease


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "final_training.csv"
)

print("Loading dataset from:")
print(DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Shape:", df.shape)


symptom_columns = [
    col for col in df.columns
    if col != "prognosis"
]


# All symptoms initially 0
symptoms = {
    symptom: 0
    for symptom in symptom_columns
}


# Example selected symptoms
symptoms["itching"] = 1
symptoms["skin_rash"] = 1


result = predict_disease(
    symptoms,
    model_name="logistic_regression"
)


print("\nPrediction Result")
print("=================")
print("Disease:", result["disease"])

if result["confidence"] is not None:
    print(
        f"Confidence: "
        f"{result['confidence']:.2f}%"
    )