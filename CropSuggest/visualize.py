"""Generate offline, headless dataset and baseline diagnostic reports."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from src.load_data import FEATURES, TARGET, load_data, select_data
from src.train import make_model, split_data

def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / name, dpi=120, bbox_inches="tight")
    plt.close(fig)

def generate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_data()
    X, y = select_data(frame)
    train, test, y_train, y_test = split_data(X, y)
    pred = make_model().fit(train, y_train).predict(test)
    summary = {"rows": len(frame), "missing": int(frame.isna().sum().sum()),
               "duplicates": int(frame.duplicated().sum()), "test_rows": len(test),
               "missing_by_column": {name: int(value) for name, value in frame.isna().sum().items()},
               "class_counts": {name: int(value) for name, value in y.value_counts().sort_index().items()},
               "seed": 42, "model": "DecisionTreeClassifier",
               "ranges": {name: {"min": float(X[name].min()), "max": float(X[name].max())}
                          for name in FEATURES}}
    fig, ax = plt.subplots(figsize=(8, 7))
    corr = X.corr()
    plot = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title("Numeric feature correlations")
    fig.colorbar(plot, ax=ax)
    save(fig, output, "correlation.png")
    fig, ax = plt.subplots(figsize=(8, 7))
    y.value_counts().sort_index().plot.barh(ax=ax)
    ax.set(xlabel="Records", title="Examples per crop")
    save(fig, output, "class_counts.png")
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for name, ax in zip(FEATURES, axes.flat):
        ax.hist(X[name], bins=20)
        ax.set(xlabel=name, ylabel="Records")
    for ax in list(axes.flat)[len(FEATURES):]:
        ax.set_visible(False)
    save(fig, output, "feature_distributions.png")
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, xticks_rotation=90,
                                                             include_values=False)
    ax.set_title("Held-out decision tree confusion matrix")
    save(fig, output, "confusion_matrix.png")
    summary.update(labels=labels, confusion_matrix=matrix.tolist(),
                   accuracy=float(accuracy_score(y_test, pred)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    print(json.dumps(generate(args.output), indent=2))

if __name__ == "__main__":
    main()
