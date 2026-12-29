"""Run FlowerSense from a terminal."""
import math

from src.load_data import load_data, select_data
from src.predict import predict
from src.train import evaluate, make_model, split_data

PROMPTS = [
    "Sepal length (cm)",
    "Sepal width (cm)",
    "Petal length (cm)",
    "Petal width (cm)",
]


def read_values():
    """Collect finite numeric values in feature order."""
    values = []
    for prompt in PROMPTS:
        value = float(input(prompt + ": "))
        if not math.isfinite(value):
            raise ValueError("Please use finite numbers.")
        values.append(value)
    return values


def main():
    print("FlowerSense | Flower species classification")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))
    print("\nPetal length (cm) per species:")
    print(frame.groupby("species")["petal_length"].agg(["min", "max"]))
    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target)
    model = make_model()
    model.fit(X_train, y_train)
    score = evaluate(model, X_test, y_test)
    print(f"Accuracy: {score:.2%}")
    answer = predict(model, read_values())
    print(f"Predicted species: {answer}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
