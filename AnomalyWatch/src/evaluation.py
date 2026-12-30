"""Compare outliers with a separate failure proxy."""

import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    average_precision_score,
)
from .data_loader import FLAGS


def evaluate(out):
    y = out["Machine failure"]
    p, r, f, _ = precision_recall_fscore_support(
        y, out.flag, average="binary", zero_division=0
    )
    return {
        "Precision": p,
        "Recall": r,
        "F1": f,
        "Average precision": average_precision_score(y, out.score),
    }, confusion_matrix(y, out.flag, labels=[0, 1])


def failure_modes(out: pd.DataFrame) -> pd.DataFrame:
    """Count alerted and missed failures for each recorded mode.

    Expects scored rows with a boolean flag column. A row with several modes
    counts once in each. Recall is NaN when a mode has no failures.
    """
    modes = out[FLAGS[1:]].eq(1)
    table = pd.DataFrame(
        {"Failures": modes.sum(), "Alerted": modes[out.flag].sum()}
    ).rename_axis("Mode")
    table["Missed"] = table.Failures - table.Alerted
    table["Recall"] = table.Alerted / table.Failures.where(table.Failures > 0)
    return table
