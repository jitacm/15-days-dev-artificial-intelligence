import numpy as np
import pandas as pd
import pytest
from src.anomaly_detector import fit
from src.data_loader import FEATURES, FLAGS, load
from src.prediction import score
from src.preprocessing import split
from src.review import deviations, queue, queue_modes, reference, top, workload


@pytest.fixture
def out():
    # Scores rank the rows 1, 3, 0, 2. Rows 1 and 2 are failures.
    rows = pd.DataFrame(0, index=range(4), columns=FLAGS)
    rows.loc[[1, 2], "Machine failure"] = 1
    rows.loc[1, "TWF"] = 1
    rows.loc[2, "OSF"] = 1
    rows["score"] = [0.1, 0.4, -0.2, 0.3]
    rows["flag"] = rows.score > 0
    rows["UDI"] = [11, 12, 13, 14]
    rows["Product ID"] = ["A", "B", "C", "D"]
    rows["Type"] = "L"
    rows[FEATURES] = 10.0
    rows.loc[1, FEATURES[3]] = 4.0
    rows.loc[3, FEATURES[4]] = 13.0
    return rows


@pytest.fixture
def ref():
    return pd.DataFrame({"median": 10.0, "spread": 2.0}, index=FEATURES)


def test_reference_uses_robust_spread():
    train = pd.DataFrame({name: [0.0, 1, 2, 3, 1000] for name in FEATURES})
    result = reference(train)
    assert (result["median"] == 2).all()
    assert result["spread"].tolist() == pytest.approx([2 / 1.349] * 5)


def test_deviation_sign_and_scale(out, ref):
    result = deviations(out, ref)
    assert result.loc[1, FEATURES[3]] == -3
    assert result.loc[3, FEATURES[4]] == 1.5


def test_deviation_without_spread(out, ref):
    ref.loc[FEATURES[3], "spread"] = 0
    assert deviations(out, ref)[FEATURES[3]].isna().all()


def test_queue_order_and_sensor(out, ref):
    result = queue(out, ref, 2)
    assert result.index.tolist() == [1, 2]
    assert result.UDI.tolist() == [12, 14]
    assert result["Furthest sensor"].tolist() == [FEATURES[3], FEATURES[4]]
    assert result.Deviation.tolist() == [-3, 1.5]


def test_queue_hides_labels(out, ref):
    assert not set(FLAGS) & set(queue(out, ref, 4))


def test_queue_missing_readings(out, ref):
    out.loc[1, FEATURES] = np.nan
    out.loc[3, FEATURES[4]] = np.nan
    result = queue(out, ref, 2)
    assert pd.isna(result.loc[1, "Furthest sensor"])
    assert np.isnan(result.loc[1, "Deviation"])
    assert result.loc[2, "Deviation"] == 0


def test_equal_scores_keep_order(out):
    out["score"] = 1.0
    assert top(out, 3).UDI.tolist() == [11, 12, 13]


@pytest.mark.parametrize("checks", [0, -1, 2.5, True, "3", None])
def test_invalid_checks(out, checks):
    with pytest.raises(ValueError):
        top(out, checks)


def test_workload(out):
    result = workload(out, [4, 1, 2, 1, 9])
    assert result.index.tolist() == [1, 2, 4]
    assert result["Failures found"].tolist() == [1, 1, 2]
    assert result["Failures missed"].tolist() == [1, 1, 0]
    assert result.Precision.tolist() == [1, 0.5, 0.5]
    assert result.Recall.tolist() == [0.5, 0.5, 1]
    assert result.Lift.tolist() == [2, 1, 1]


def test_workload_without_failures(out):
    out["Machine failure"] = 0
    result = workload(out, [2])
    assert result.Recall.isna().all() and result.Lift.isna().all()
    assert result.Precision.tolist() == [0]


def test_queue_modes(out):
    result = queue_modes(out, 2)
    assert result.loc["TWF", ["Failures", "Found", "Missed"]].tolist() == [1, 1, 0]
    assert result.loc["OSF", ["Failures", "Found", "Missed"]].tolist() == [1, 0, 1]


def test_real_ranking_ignores_contamination():
    train, test = split(load())
    low, high = (workload(score(fit(train, r), test), [50, 100]) for r in (0.01, 0.2))
    pd.testing.assert_frame_equal(low, high)
    assert low["Failures found"].tolist() == [10, 17]
