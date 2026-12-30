"""Run the sequence holdout experiment."""

from src.data_loader import load
from src.preprocessing import split
from src.anomaly_detector import fit
from src.prediction import score
from src.evaluation import evaluate

if __name__ == "__main__":
    train, test = split(load())
    scores, matrix = evaluate(score(fit(train), test))
    for name, value in scores.items():
        print(f"{name}: {value:.3f}")
    normal, false_alarms, missed, caught = matrix.ravel()
    print(f"Failures caught: {caught}")
    print(f"Failures missed: {missed}")
    print(f"False alarms: {false_alarms}")
    print(f"Normal readings not flagged: {normal}")
