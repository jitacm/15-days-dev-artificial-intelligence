"""Run CropSuggest from a terminal."""
import math

from src.load_data import load_data, select_data
from src.predict import predict
from src.train import evaluate, make_model, split_data

PROMPTS = [
    "N ratio",
    "P ratio",
    "K ratio",
    "Temperature (C)",
    "Relative humidity (%)",
    "Soil pH",
    "Rainfall (mm)",
]


def read_values():
    """Collect finite numeric values in feature order."""
    values = []
    for prompt in PROMPTS:
        while True:
            raw_value = input(prompt + ": ")
            try:
                value = float(raw_value)
            except ValueError:
                print("Please enter a numeric value.")
                continue

            if not math.isfinite(value):
                print("Please enter a finite number.")
                continue

            if prompt == "Relative humidity (%)" and not 0 <= value <= 100:
                print("Relative humidity must be between 0 and 100%. Please try again.")
                continue

            values.append(value)
            break

    return values


def main():
    print("CropSuggest | Crop recommendation")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))
    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target)
    model = make_model()
    model.fit(X_train, y_train)
    score = evaluate(model, X_test, y_test)
    print(f"Accuracy: {score:.2%}")
    print("Educational prediction only. Consult a local agricultural expert before farming decisions.")
    answer = predict(model, read_values())
    print(f"Predicted crop: {answer}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
