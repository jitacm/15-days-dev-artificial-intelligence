"""Run CropSuggest from a terminal."""
import argparse
import math

from src.batch import predict_readings, read_readings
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
        value = float(input(prompt + ": "))
        if not math.isfinite(value):
            raise ValueError("Please use finite numbers.")
        values.append(value)
    return values


def show_file_predictions(model, readings, problems):
    """Print one crop per valid row, then the rows that were skipped."""
    for line, crop in predict_readings(model, readings):
        print(f"Line {line}: {crop}")
    for line, reason in problems:
        print(f"Line {line}: skipped, {reason}")
    print(f"Predicted {len(readings)} of {len(readings) + len(problems)} rows.")


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Predict a crop label from field readings.")
    parser.add_argument("--input", metavar="CSV", help="predict every row of a CSV file")
    options = parser.parse_args(arguments)
    # Read the file first so a bad path or header is reported before training.
    file_rows = read_readings(options.input) if options.input is not None else None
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
    if file_rows is not None:
        show_file_predictions(model, *file_rows)
        return
    answer = predict(model, read_values())
    print(f"Predicted crop: {answer}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
