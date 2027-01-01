"""Print test metrics after training."""

from src.data_loader import load
from src.prediction import restore
from src.evaluation import evaluate

if __name__ == "__main__":
    model_state = restore()
    if model_state is None:
        raise ValueError("Restored model state is missing.")
    test_data = list(load())
    if not test_data:
        raise ValueError("Loaded test dataset is empty.")
    print(evaluate(model_state, *test_data)
    
