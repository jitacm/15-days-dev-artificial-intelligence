"""Show how the duplicate threshold changes the results."""

from src.data_loader import load
from src.evaluation import evaluate

if __name__ == "__main__":
    frame, pairs = load()
    print("Threshold  Precision  Recall  F1")
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5):
        scores, _, _ = evaluate(frame, pairs, threshold)
        print(
            f"{threshold:<11}{scores['Precision']:<11.3f}"
            f"{scores['Recall']:<8.3f}{scores['F1']:.3f}"
        )