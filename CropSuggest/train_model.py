"""Independent model benchmark; final holdout is never used for selection."""
import argparse
import json
from pathlib import Path
import joblib
import sklearn
from sklearn.model_selection import cross_validate
from sklearn.metrics import accuracy_score, f1_score
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from src.load_data import FEATURES, TARGET, load_data, select_data
from src.train import split_data


def benchmark(seed=42):
    frame = load_data()
    X, y = select_data(frame)
    train, test, y_train, y_test = split_data(X, y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y_train))
    candidates = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "decision_tree": DecisionTreeClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }

    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results = {}
    for name, model in candidates.items():
        values = cross_validate(model, train, y_train, cv=folds, scoring=scoring, error_score="raise")
        record = {f"{metric}_{stat}": float(getattr(values[f"test_{metric}"], stat)())
                  for metric in scoring for stat in ("mean", "std")}
        record["parameters"] = model.get_params(deep=False)
        results[name] = record
    selected = max(results, key=lambda name: results[name]["macro_f1_mean"])
    model = candidates[selected].fit(train, y_train)
    pred = model.predict(test)
    heldout = {"accuracy": float(accuracy_score(y_test, pred)),
               "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0))}
    report = {"seed": seed, "holdout_seed": 42, "folds": len(folds),
              "train_rows": len(train), "test_rows": len(test), "features": list(train.columns),
              "target": TARGET, "candidates": results, "selected": selected,
              "holdout": heldout, "documented_baseline": 0.9795454545454545,
              "baseline_metric": "accuracy", "sklearn_version": sklearn.__version__,
              "train_indices": train.index.tolist(), "test_indices": test.index.tolist()}
    model.training_metadata_ = report
    return report, model, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="CV/model seed; holdout stays fixed at 42")
    parser.add_argument("--metrics", type=Path, default=Path("reports/figures/training_metrics.json"))
    parser.add_argument("--artifact", type=Path, help="Optional trusted local joblib model")
    args = parser.parse_args()
    report, model, _ = benchmark(args.seed)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.artifact:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.artifact)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
