"""Estimate prices for several listings stored in a local CSV."""
import numpy as np
import pandas as pd

from .load_data import FEATURES


def read_listings(path):
    """Read listing columns as text so invalid cells can be reported."""
    frame = pd.read_csv(path, dtype=str, index_col=False)
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame.empty:
        raise ValueError("The listings file has no rows.")
    return frame


def find_problems(raw, numbers):
    """Describe the unusable fields in each row, or return an empty string."""
    problems = []
    for index in range(len(raw)):
        notes = []
        for name in FEATURES:
            value = numbers[name].iloc[index]
            if pd.isna(raw[name].iloc[index]):
                notes.append(f"{name} is missing")
            elif not np.isfinite(value):
                notes.append(f"{name} is not a finite number")
            elif value < 0 or (name == "area" and value == 0):
                notes.append(f"{name} is out of range")
        problems.append("; ".join(notes))
    return problems


def predict_listings(model, frame):
    """Return one result per listing in input order.

    Rows count listings from 1 without the header. Unusable listings keep
    their place, with a blank estimate and an explanation.
    """
    numbers = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    numbers = numbers.astype(float)
    result = numbers.copy()
    result.insert(0, "row", range(1, len(frame) + 1))
    result["estimated_price"] = np.nan
    result["problem"] = find_problems(frame, numbers)
    usable = result["problem"] == ""
    if usable.any():
        result.loc[usable, "estimated_price"] = model.predict(
            numbers.loc[usable, FEATURES]
        )
    return result


def show_listings(result):
    """Print estimates and rejected rows followed by the totals."""
    for item in result.to_dict("records"):
        if item["problem"]:
            print(f"Row {item['row']}: skipped ({item['problem']})")
        else:
            print(f"Row {item['row']}: {item['estimated_price']:,.2f}")
    skipped = int((result["problem"] != "").sum())
    print(f"Estimated {len(result) - skipped} of {len(result)} listings.")
