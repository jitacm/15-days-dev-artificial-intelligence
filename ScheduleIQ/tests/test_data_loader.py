
from pathlib import Path
import shutil

import pandas as pd
import pytest

from src.data_loader import College


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("faculty_id", "Unknown faculty ID"),
        ("subject_id", "Unknown subject ID"),
        ("division_id", "Unknown division ID"),
    ],
)
def test_unknown_assignment_reference(tmp_path, column, message):
    for path in DATA.glob("*.csv"):
        shutil.copy(path, tmp_path / path.name)

    file_path = tmp_path / "teaching_assignments.csv"
    assignments = pd.read_csv(file_path)
    assignments[column] = assignments[column].astype("object")
    assignments.loc[0, column] = "UNKNOWN"
    assignments.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match=message):
        College(tmp_path)


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("faculty_id", "Availability contains unknown faculty IDs"),
        ("slot_id", "Availability contains unknown slot IDs"),
    ],
)
def test_unknown_availability_reference(tmp_path, column, message):
    for path in DATA.glob("*.csv"):
        shutil.copy(path, tmp_path / path.name)

    file_path = tmp_path / "availability.csv"
    availability = pd.read_csv(file_path)
    availability[column] = availability[column].astype("object")
    availability.loc[0, column] = "UNKNOWN"
    availability.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match=message):
        College(tmp_path)
