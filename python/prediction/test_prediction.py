from predict import predict_disease


symptoms = {
    "itching": 1,
    "skin_rash": 1,
    "continuous_sneezing": 0,
    "shivering": 0
}


result = predict_disease(
    symptoms,
    model_name="logistic_regression"
)

print("Prediction Result")
print("=================")
print("Disease:", result["disease"])

if result["confidence"] is not None:
    print(
        f"Confidence: "
        f"{result['confidence']:.2f}%"
    )