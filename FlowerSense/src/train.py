"""Train and select a reproducible Iris classifier without holdout leakage."""
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .load_data import DATA, FEATURES, LABELS, ROOT, TARGET, clean_data, load_data, select_data

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MODEL_PATH = ROOT / "models" / "flower_model.joblib"


def split_data(features, target):
    return train_test_split(features, target, test_size=TEST_SIZE,
                            random_state=SEED, stratify=target)


def make_model():
    """Scaled KNN baseline, retained for compatibility."""
    return Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))])


def evaluate(model, features, target):
    return accuracy_score(target, model.predict(features))


def candidate_specs():
    return [
        ("Dummy baseline", Pipeline([("model", DummyClassifier(strategy="most_frequent"))]), {}),
        ("KNN", make_model(), {"model__n_neighbors": [3, 5, 7, 9], "model__weights": ["uniform", "distance"]}),
        ("Logistic regression", Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=SEED))]),
         {"model__C": [0.1, 1, 10, 100]}),
        ("SVM", Pipeline([("scale", StandardScaler()), ("model", SVC(probability=True, random_state=SEED))]),
         {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.1, 1]}),
        ("Random forest", Pipeline([("model", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1))]),
         {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 2]}),
    ]


def select_model(X_train, y_train):
    """Tune every candidate only on shared training CV folds; rank by mean macro F1."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows, all_trials, fitted = [], [], {}
    for name, estimator, grid in candidate_specs():
        search = GridSearchCV(estimator, grid, scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                              refit="macro_f1", cv=cv, n_jobs=1, error_score="raise")
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        i = search.best_index_
        rows.append({"model": name, "cv_macro_f1_mean": search.best_score_,
                     "cv_macro_f1_std": search.cv_results_["std_test_macro_f1"][i],
                     "cv_accuracy_mean": search.cv_results_["mean_test_accuracy"][i],
                     "parameters": json.dumps(search.best_params_, sort_keys=True)})
        trials = pd.DataFrame(search.cv_results_)[["params", "mean_test_macro_f1", "std_test_macro_f1", "mean_test_accuracy", "rank_test_macro_f1"]].copy()
        trials.insert(0, "model", name)
        all_trials.append(trials)
    comparison = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False, kind="stable").reset_index(drop=True)
    winner = comparison.iloc[0]["model"]
    return winner, fitted[winner], comparison, pd.concat(all_trials, ignore_index=True)


def distribution(y_train, y_test):
    return pd.DataFrame({"train": y_train.value_counts(), "test": y_test.value_counts()}).reindex(LABELS).fillna(0).astype(int).assign(total=lambda f: f.train + f.test)


def create_figures(raw, dist, comparison, matrix, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=160, bbox_inches="tight")
        plt.close(fig)

    colors = ["#22816c", "#be6f29", "#626bb0"]
    fig, ax = plt.subplots(figsize=(7, 4))
    dist[["train", "test"]].plot.bar(ax=ax, color=["#22816c", "#deab46"], rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, padding=3)
    ax.set(ylabel="Flowers", title="Stratified training and test distribution", ylim=(0, 48), xlabel="")
    save(fig, "split_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(comparison.model[::-1], comparison.cv_macro_f1_mean[::-1], xerr=comparison.cv_macro_f1_std[::-1],
            color="#22816c", capsize=3)
    ax.set(xlim=(0, 1.08), xlabel="Mean macro F1 (± 1 fold SD)", title="Model selection: training-only 5-fold CV")
    save(fig, "model_comparison.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=[s.replace("Iris ", "") for s in LABELS]).plot(ax=ax, cmap="Greens", colorbar=False)
    ax.set_title("Untouched test set — confusion matrix")
    save(fig, "confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for (species, rows), color in zip(raw.groupby(TARGET), colors):
        ax.scatter(rows.petal_length, rows.petal_width, label=species, alpha=.8, c=color, edgecolors="white", linewidths=.4)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)", title="Petal measurements — training set only")
    ax.legend()
    save(fig, "petal_scatter.png")


def run_training(data_path=DATA, output_root=ROOT):
    """Return in-memory results and write a complete reproducible artifact bundle."""
    output_root = Path(output_root)
    folders = {name: output_root / name for name in ["models", "reports", "data/processed"]}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    raw = load_data(data_path)
    frame = clean_data(raw)
    X, y = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(X, y)
    winner, model, comparison, trials = select_model(X_train, y_train)
    # GridSearchCV refits its best candidate on all training rows; test rows never enter fit.
    pred = model.predict(X_test)
    train_pred = model.predict(X_train)
    matrix = confusion_matrix(y_test, pred, labels=LABELS)
    dist = distribution(y_train, y_test)
    report = classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)
    metrics = {
        "dataset_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "raw_rows": len(raw), "duplicates_removed": len(raw)-len(frame), "clean_rows": len(frame),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "random_state": SEED, "test_fraction_requested": TEST_SIZE, "cv_folds": CV_FOLDS,
        "selected_model": winner, "best_parameters": json.loads(comparison.iloc[0]["parameters"]),
        "selection_metric": "mean CV macro F1", "cv_macro_f1": float(comparison.iloc[0].cv_macro_f1_mean),
        "cv_macro_f1_std": float(comparison.iloc[0].cv_macro_f1_std),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "test_macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
        "test_correct": int((pred == y_test.to_numpy()).sum()),
        "labels": LABELS, "features": FEATURES, "confusion_matrix": matrix.tolist(),
        "class_distribution": dist.to_dict(orient="index"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
    }
    processed = folders["data/processed"]
    for name, a, b in [("train", X_train, y_train), ("test", X_test, y_test)]:
        a.assign(species=b).sort_index().to_csv(processed / f"{name}.csv", index_label="source_row")
    pd.DataFrame({"source_row": X_test.index, "actual": y_test.to_numpy(), "predicted": pred,
                  "correct": pred == y_test.to_numpy()}).sort_values("source_row").to_csv(folders["reports"] / "test_predictions.csv", index=False)
    dist.to_csv(folders["reports"] / "class_distribution.csv", index_label="species")
    comparison.to_csv(folders["reports"] / "model_comparison.csv", index=False)
    trials.to_csv(folders["reports"] / "cv_trials.csv", index=False)
    pd.DataFrame(report).T.to_csv(folders["reports"] / "classification_report.csv", index_label="label")
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(folders["reports"] / "confusion_matrix.csv", index_label="actual")
    (folders["reports"] / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    joblib.dump(model, folders["models"] / MODEL_PATH.name)
    (folders["models"] / "metadata.json").write_text(json.dumps(metrics, indent=2) + "\n")
    create_figures(X_train.assign(species=y_train), dist, comparison, matrix, folders["reports"] / "figures")
    return {"model": model, "metrics": metrics, "comparison": comparison, "trials": trials, "distribution": dist,
            "classification_report": pd.DataFrame(report).T, "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "predictions": pred}


if __name__ == "__main__":
    results = run_training()
    print(results["distribution"].to_string())
    print(results["comparison"].to_string(index=False))
    print(json.dumps(results["metrics"], indent=2))
