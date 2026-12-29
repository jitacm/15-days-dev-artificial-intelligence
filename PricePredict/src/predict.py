"""Predict a single example with a fitted model."""

from pathlib import Path
import pandas as pd

from .load_data import FEATURES


def predict(model, values):
    """Attach the training column names to one row of measurements."""
    sample = pd.DataFrame([values], columns=FEATURES)
    return model.predict(sample)[0]


def export_prediction_to_csv(values, predicted_price, output_path):
    """Save property inputs and predicted price to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(zip(FEATURES, values))
    row["predicted_price"] = round(float(predicted_price), 2)
    pd.DataFrame([row]).to_csv(path, index=False)
    return path
