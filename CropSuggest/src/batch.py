"""Predict crops for a CSV file of readings."""
import csv
import math

import pandas as pd

from .load_data import FEATURES

# Lowest and highest value that can be a real reading. None means no upper limit.
LIMITS = {
    "N": (0, None),
    "P": (0, None),
    "K": (0, None),
    "humidity": (0, 100),
    "ph": (0, 14),
    "rainfall": (0, None),
}


def check_value(name, text):
    """Return one reading as a number or raise ValueError with the reason."""
    text = (text or "").strip()
    if not text:
        raise ValueError(f"{name} is blank")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} is not a finite number")
    low, high = LIMITS.get(name, (None, None))
    if low is not None and value < low:
        raise ValueError(f"{name} is below {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} is above {high}")
    return value


def read_readings(path):
    """Return valid (line, values) pairs and (line, reason) pairs for bad rows."""
    readings, problems = [], []
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = [(name or "").strip() for name in reader.fieldnames or []]
        missing = [name for name in FEATURES if name not in columns]
        if missing:
            raise ValueError(f"Input file is missing columns: {', '.join(missing)}")
        repeated = [name for name in FEATURES if columns.count(name) > 1]
        if repeated:
            raise ValueError(f"Input file repeats columns: {', '.join(repeated)}")
        reader.fieldnames = columns
        try:
            for row in reader:
                try:
                    if None in row:
                        raise ValueError("row has more values than the header")
                    values = [check_value(name, row[name]) for name in FEATURES]
                except ValueError as error:
                    problems.append((reader.line_num, str(error)))
                else:
                    readings.append((reader.line_num, values))
        except csv.Error as error:
            raise ValueError(f"Cannot read input file near line {reader.line_num}: {error}") from error
    if not readings and not problems:
        raise ValueError("Input file has no readings.")
    return readings, problems


def predict_readings(model, readings):
    """Return (line, crop) pairs in file order."""
    if not readings:
        return []
    table = pd.DataFrame([values for _, values in readings], columns=FEATURES)
    return [(line, crop) for (line, _), crop in zip(readings, model.predict(table))]
