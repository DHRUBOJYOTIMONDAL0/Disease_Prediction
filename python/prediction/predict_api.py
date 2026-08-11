import sys
import json

from predict import predict_disease


def main():

    try:
        # Read JSON sent by Node.js
        input_data = sys.stdin.read()

        data = json.loads(input_data)

        model = data.get("model")
        symptoms = data.get("symptoms", {})

        if not model:
            raise ValueError("Model is required")

        if not isinstance(symptoms, dict):
            raise ValueError("Symptoms must be an object")

        # Run prediction
        result = predict_disease(
            symptoms,
            model_name=model
        )

        # Return JSON to Node.js
        print(json.dumps(result))

    except Exception as error:

        print(
            json.dumps({
                "success": False,
                "error": str(error)
            })
        )

        sys.exit(1)


if __name__ == "__main__":
    main()