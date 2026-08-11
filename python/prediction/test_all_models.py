from predict import predict_disease


# Example symptoms
symptoms = {
    "itching": 1,
    "skin_rash": 1
}


models = [
    "logistic_regression",
    "random_forest",
    "svm",
    "ann",
    "dnn"
]


print("\nDisease Prediction - Model Comparison")
print("=" * 50)

for model in models:

    result = predict_disease(
        symptoms,
        model_name=model
    )

    print(
        f"{result['model']:<22}"
        f" → {result['disease']:<30}"
        f" Confidence: {result['confidence']:.2f}%"
    )