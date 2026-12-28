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
    for index, prompt in enumerate(PROMPTS):
        while True:
            try:
                value = float(input(prompt + ": "))
            except ValueError:
                value = math.nan
            if index == 0:
                valid, hint = value > 0, "a number above 0"
            else:
                valid = value >= 0 and value.is_integer()
                hint = "a whole number, 0 or more"
            if valid and math.isfinite(value):
                break
            print(f"Please enter {hint}.")
        values.append(value)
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
