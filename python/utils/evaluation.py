from sklearn.metrics import accuracy_score, classification_report


def evaluate(model, x_test, y_test):
    predictions = model.predict(x_test)
    return {"accuracy": float(accuracy_score(y_test, predictions)), "report": classification_report(y_test, predictions, zero_division=0)}
