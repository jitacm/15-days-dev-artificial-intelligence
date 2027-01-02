"""Read and validate FlowerSense's original measurements."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "dataset.csv"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
LABELS = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]


def load_data(path=DATA):
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Empty data or missing columns: {sorted(missing)}")
    frame = frame[FEATURES + [TARGET]].copy()
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    values = frame[FEATURES].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Measurements must be finite and positive.")
    if frame[TARGET].isna().any() or set(frame[TARGET]) != set(LABELS):
        raise ValueError("Expected all three known Iris species and no missing labels.")
    if frame.groupby(FEATURES)[TARGET].nunique().gt(1).any():
        raise ValueError("Identical measurements have conflicting species labels.")
    return frame


def clean_data(frame):
    """Remove exact repeats before splitting, preserving source row indices."""
    return frame.drop_duplicates(subset=FEATURES + [TARGET]).copy()


def select_data(frame):
    return frame[FEATURES], frame[TARGET]
