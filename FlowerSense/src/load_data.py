"""Load and audit the local FlowerSense table. No downloads are needed."""

import math
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
VALID_SPECIES = ("Iris Setosa", "Iris Versicolor", "Iris Virginica")
SPECIES_COLORS = {
    "Iris Setosa": "#1b9e77",
    "Iris Versicolor": "#d95f02",
    "Iris Virginica": "#7570b3",
}


def load_data(path=DATA):
    """Read a fresh table and check the fields used by the model.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Path to a CSV file containing the four measurement columns (cm) and
        the ``species`` target column.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset with shape ``(n_rows, n_columns)``.
    """
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("The dataset has no rows.")
    return frame


def select_data(frame, feature_columns=FEATURES):
    """Select predictors in the same order used at prediction time.

    Parameters
    ----------
    frame : pandas.DataFrame
        Dataset containing predictor columns and ``TARGET``.
    feature_columns : sequence of str, optional
        Ordered measurement column names in centimetres.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series]
        ``(features, target)`` pair where ``features`` has shape
        ``(n_rows, len(feature_columns))``.
    """
    columns = list(feature_columns)
    missing = set(columns + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return frame[columns], frame[TARGET]


def audit_measurements(frame, feature_columns=FEATURES):
    """Flag missing, non-numeric, non-finite, or nonpositive measurements.

    Each flagged issue records the row index, field name, raw value, and
    reason so callers can inspect anomalies without modifying the raw table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table containing petal and sepal dimensions in centimetres.
    feature_columns : sequence of str, optional
        Measurement columns to audit.

    Returns
    -------
    list[dict[str, object]]
        List of issue dictionaries with keys ``row``, ``field``, ``value``,
        and ``issue``.
    """
    issues = []
    for column in feature_columns:
        if column not in frame.columns:
            issues.append(
                {
                    "row": None,
                    "field": column,
                    "value": None,
                    "issue": "missing_column",
                }
            )
            continue

        for row_index, raw_value in frame[column].items():
            if pd.isna(raw_value):
                issues.append(
                    {
                        "row": row_index,
                        "field": column,
                        "value": raw_value,
                        "issue": "missing",
                    }
                )
                continue

            if isinstance(raw_value, bool):
                issues.append(
                    {
                        "row": row_index,
                        "field": column,
                        "value": raw_value,
                        "issue": "non_numeric",
                    }
                )
                continue

            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                issues.append(
                    {
                        "row": row_index,
                        "field": column,
                        "value": raw_value,
                        "issue": "non_numeric",
                    }
                )
                continue

            if not math.isfinite(numeric_value):
                issues.append(
                    {
                        "row": row_index,
                        "field": column,
                        "value": raw_value,
                        "issue": "non_finite",
                    }
                )
            elif numeric_value <= 0:
                issues.append(
                    {
                        "row": row_index,
                        "field": column,
                        "value": numeric_value,
                        "issue": "nonpositive",
                    }
                )
    return issues


def format_audit_report(issues):
    """Format measurement audit issues as readable lines.

    Parameters
    ----------
    issues : sequence of dict
        Output from :func:`audit_measurements`.

    Returns
    -------
    str
        Human-readable summary string.
    """
    if not issues:
        return "Measurement audit: no missing or nonpositive values found."
    lines = [f"Measurement audit: {len(issues)} issue(s) found:"]
    for item in issues:
        row = item["row"]
        field = item["field"]
        value = item["value"]
        issue = item["issue"]
        if row is None:
            lines.append(f"  - field '{field}': {issue}")
        else:
            lines.append(f"  - row {row}, field '{field}': {issue} ({value!r})")
    return "\n".join(lines)


def species_petal_length_ranges(frame, target_column=TARGET):
    """Return count, min, and max petal length (cm) per species.

    Parameters
    ----------
    frame : pandas.DataFrame
        Dataset containing ``petal_length`` and ``target_column``.
    target_column : str, optional
        Species label column name.

    Returns
    -------
    pandas.DataFrame
        Summary indexed by species with columns ``count``, ``min``, ``max``.
    """
    return frame.groupby(target_column)["petal_length"].agg(
        count="count", min="min", max="max"
    )


def find_repeated_flowers(frame, feature_columns=FEATURES, target_column=TARGET):
    """Count identical measurement rows alongside their species labels.

    The original table is left completely intact (no rows are dropped).

    Parameters
    ----------
    frame : pandas.DataFrame
        Full iris table.
    feature_columns : sequence of str, optional
        Measurement column names.
    target_column : str, optional
        Species label column name.

    Returns
    -------
    pandas.DataFrame
        Repeated measurement combinations with an ``occurrences`` column.
    """
    group_columns = list(feature_columns) + [target_column]
    counts = (
        frame.groupby(group_columns, dropna=False)
        .size()
        .reset_index(name="occurrences")
    )
    return counts[counts["occurrences"] > 1].reset_index(drop=True)
