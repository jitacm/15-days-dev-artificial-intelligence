"""Run PricePredict from a terminal."""
import math

from src.load_data import load_data, select_data
from src.predict import predict
from src.train import evaluate, make_model, split_data

PROMPTS = [
    "Area (source units)",
    "Bedrooms",
    "Bathrooms",
    "Stories",
    "Parking spaces",
]


def read_values():
    """Collect finite numeric values in feature order."""
    values = []

    for prompt in PROMPTS:
        while True:
            try:
                value = float(input(prompt + ": "))

                if not math.isfinite(value):
                    raise ValueError("Please use finite numbers.")

                if prompt == "Bedrooms" and (
                    value < 0 or not value.is_integer()
                ):
                    print("Please enter a non-negative whole number.")
                    continue

                values.append(value)
                break

            except ValueError:
                print("Please enter a valid number.")

    return values


def main():
    print("PricePredict | House price prediction")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))
    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target)
    model = make_model()
    model.fit(X_train, y_train)
    score = evaluate(model, X_test, y_test)
    print(f"Mean absolute error: {score:,.2f}")
    print("A model estimate in source units, not a property valuation.")
    answer = predict(model, read_values())
    print(f"Estimated price (source units): {answer:,.2f}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
