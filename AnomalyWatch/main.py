"""Run the sequence holdout experiment."""

from src.data_loader import load
from src.preprocessing import split
from src.anomaly_detector import fit
from src.prediction import score
from src.evaluation import evaluate

if __name__ == "__main__":
    train, test = split(load())
    if not train or not test:
        raise ValueError("Train and test splits must be non-empty.")
    print(evaluate(score(fit(train), test)))
