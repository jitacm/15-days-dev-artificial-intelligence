"""Rank unusual readings for a limited number of manual checks."""

import pandas as pd
from .data_loader import FEATURES
from .evaluation import failure_modes
from .preprocessing import sensors

IQR_TO_SD = 1.349  # Interquartile range of a standard normal distribution.


def reference(train: pd.DataFrame) -> pd.DataFrame:
    """Return the median and robust spread of each sensor in the training rows."""
    x = sensors(train)
    spread = (x.quantile(0.75) - x.quantile(0.25)) / IQR_TO_SD
    return pd.DataFrame({"median": x.median(), "spread": spread})


def deviations(rows: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Signed distance from the training median in robust standard deviations.

    A missing reading or a sensor with no spread gives NaN.
    """
    return (sensors(rows) - ref["median"]) / ref["spread"].where(ref["spread"] > 0)


def top(out: pd.DataFrame, checks: int) -> pd.DataFrame:
    """Return the highest scores first. Equal scores keep the record order."""
    if isinstance(checks, bool) or not isinstance(checks, int) or checks < 1:
        raise ValueError("Use a whole number of checks, at least 1.")
    return out.sort_values("score", ascending=False, kind="stable").head(checks)


def queue(out: pd.DataFrame, ref: pd.DataFrame, checks: int) -> pd.DataFrame:
    """List the readings to check first and the sensor furthest from normal.

    Failure labels are left out, because a reviewer would not have them.
    """
    rows = top(out, checks)
    far = deviations(rows, ref)
    known = far.notna().any(axis=1)
    sensor = far[known].abs().idxmax(axis=1).reindex(rows.index)
    size = [
        far.at[i, name] if known.at[i] else float("nan") for i, name in sensor.items()
    ]
    table = rows[["UDI", "Product ID", "Type", "score", "flag"]].assign(
        **{"Furthest sensor": sensor, "Deviation": size}
    )
    table = table.join(rows[FEATURES])
    table.insert(0, "Rank", range(1, len(rows) + 1))
    return table.rename(columns={"score": "Score", "flag": "Alert"}).set_index("Rank")


def workload(out: pd.DataFrame, sizes: list[int]) -> pd.DataFrame:
    """Compare queue lengths with the recorded failures.

    Precision is the share of checks that meet a failure. Lift divides it by
    the failure rate of all rows, so 1 matches checking rows at random.
    """
    failed = out["Machine failure"].eq(1)
    total = int(failed.sum())
    rows = []
    for size in sorted(set(sizes)):
        found = top(out, size)
        hits = int(failed.loc[found.index].sum())
        precision = hits / len(found)
        rows.append(
            {
                "Checks": len(found),
                "Failures found": hits,
                "Failures missed": total - hits,
                "Precision": precision,
                "Recall": hits / total if total else float("nan"),
                "Lift": precision / (total / len(out)) if total else float("nan"),
            }
        )
    return pd.DataFrame(rows).drop_duplicates("Checks").set_index("Checks")


def queue_modes(out: pd.DataFrame, checks: int) -> pd.DataFrame:
    """Count the failures of each mode that a queue of this length would meet."""
    chosen = out.index.isin(top(out, checks).index)
    return failure_modes(out.assign(flag=chosen)).rename(columns={"Alerted": "Found"})
