"""Training, preprocessing, feature engineering, and evaluation helpers.

All preprocessing steps are fit strictly on training data to prevent data
leakage. The baseline split uses ``random_state=42`` with stratification.
"""

from collections import Counter
import math
import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .load_data import FEATURES, VALID_SPECIES

BASELINE_SEED = 42
TEST_SIZE = 0.2


def split_data(features, target):
    """Reserve one fifth of the rows before fitting anything.

    Uses ``random_state=42`` and stratification to match the baseline split
    (120 training rows, 30 holdout rows for the 150-row Iris table).

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test)``.
    """
    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=BASELINE_SEED,
        stratify=target,
    )


def make_model(n_neighbors=5, algorithm="auto"):
    """Return an unfitted K-nearest neighbors classifier.

    Parameters
    ----------
    n_neighbors : int, optional
        Number of neighbours voting on each prediction. Baseline is ``5``.
    algorithm : {"auto", "ball_tree", "kd_tree", "brute"}, optional
        Neighbour lookup algorithm. Baseline is ``"auto"``.
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors, algorithm=algorithm)


def evaluate(model, features, target):
    """Measure accuracy on unseen rows.

    Returns
    -------
    float
        Fraction of correctly labelled rows in ``[0.0, 1.0]``.
    """
    return accuracy_score(target, model.predict(features))


def make_scaled_knn_pipeline(n_neighbors=5):
    """Build a Pipeline that fits StandardScaler before KNN inside fit().

    Standardising each feature to zero mean and unit variance keeps larger
    measurement ranges from dominating Euclidean distances.
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ]
    )


def compare_standard_scaling(X_train, X_test, y_train, y_test, n_neighbors=5):
    """Compare raw KNN against KNN with a training-fitted StandardScaler.

    The scaler is fit only on ``X_train`` so test rows never influence the
    computed mean or standard deviation.

    Returns
    -------
    dict
        Comparison accuracies, fitted ``pipeline``, fitted ``scaler``, and
        per-feature ``scaler_mean`` / ``scaler_scale`` dictionaries.
    """
    baseline = make_model(n_neighbors=n_neighbors)
    baseline.fit(X_train, y_train)
    baseline_accuracy = evaluate(baseline, X_test, y_test)

    pipeline = make_scaled_knn_pipeline(n_neighbors=n_neighbors)
    pipeline.fit(X_train, y_train)
    scaled_accuracy = evaluate(pipeline, X_test, y_test)

    scaler = pipeline.named_steps["scaler"]
    columns = list(X_train.columns)
    return {
        "baseline_accuracy": float(baseline_accuracy),
        "scaled_accuracy": float(scaled_accuracy),
        "pipeline": pipeline,
        "scaler": scaler,
        "scaler_mean": {
            col: float(val) for col, val in zip(columns, scaler.mean_)
        },
        "scaler_scale": {
            col: float(val) for col, val in zip(columns, scaler.scale_)
        },
    }


def make_minmax_knn_pipeline(n_neighbors=5):
    """Build a Pipeline that fits MinMaxScaler before KNN inside fit().

    Rescales each dimension using training minima and maxima so unseen
    extreme values cannot shift the training bounds.
    """
    return Pipeline(
        [
            ("scaler", MinMaxScaler()),
            ("model", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ]
    )


def compare_range_normalisation(
    X_train, X_test, y_train, y_test, n_neighbors=5
):
    """Compare raw KNN against KNN with a training-fitted MinMaxScaler.

    Returns
    -------
    dict
        Comparison accuracies, fitted ``pipeline``, fitted ``scaler``, and
        per-feature ``data_min`` / ``data_max`` dictionaries from ``X_train``.
    """
    baseline = make_model(n_neighbors=n_neighbors)
    baseline.fit(X_train, y_train)
    baseline_accuracy = evaluate(baseline, X_test, y_test)

    pipeline = make_minmax_knn_pipeline(n_neighbors=n_neighbors)
    pipeline.fit(X_train, y_train)
    normalised_accuracy = evaluate(pipeline, X_test, y_test)

    scaler = pipeline.named_steps["scaler"]
    columns = list(X_train.columns)
    return {
        "baseline_accuracy": float(baseline_accuracy),
        "normalised_accuracy": float(normalised_accuracy),
        "pipeline": pipeline,
        "scaler": scaler,
        "data_min": {
            col: float(val) for col, val in zip(columns, scaler.data_min_)
        },
        "data_max": {
            col: float(val) for col, val in zip(columns, scaler.data_max_)
        },
    }


def compute_petal_ratio(petal_length, petal_width):
    """Return petal length divided by petal width with a zero guard.

    Parameters
    ----------
    petal_length : float
        Petal length in centimetres.
    petal_width : float
        Petal width in centimetres.

    Returns
    -------
    float
        Dimensionless length-to-width ratio, or ``0.0`` when ``petal_width``
        is zero.
    """
    length = float(petal_length)
    width = float(petal_width)
    if not math.isfinite(length) or not math.isfinite(width):
        raise ValueError("Petal dimensions must be finite numbers.")
    if width == 0.0:
        return 0.0
    return length / width


def add_petal_ratio(
    frame, length_col="petal_length", width_col="petal_width"
):
    """Return a copy of ``frame`` with a ``petal_ratio`` column.

    Uses only measurement columns (never label data) and applies a zero
    guard when ``width_col`` is zero.
    """
    result = frame.copy()
    result["petal_ratio"] = [
        compute_petal_ratio(length, width)
        for length, width in zip(result[length_col], result[width_col])
    ]
    return result


def compute_sepal_footprint(sepal_length, sepal_width):
    """Return sepal length multiplied by sepal width in square centimetres."""
    length = float(sepal_length)
    width = float(sepal_width)
    if not math.isfinite(length) or not math.isfinite(width):
        raise ValueError("Sepal dimensions must be finite numbers.")
    return length * width


def add_sepal_footprint(
    frame, length_col="sepal_length", width_col="sepal_width"
):
    """Return a copy of ``frame`` with ``sepal_footprint_cm2`` (cm^2).

    Uses only predictor measurements (sepal length x sepal width) and never
    references the species target column.
    """
    result = frame.copy()
    result["sepal_footprint_cm2"] = [
        compute_sepal_footprint(length, width)
        for length, width in zip(result[length_col], result[width_col])
    ]
    return result


def compare_engineered_features(
    X_train, X_test, y_train, y_test, n_neighbors=5
):
    """Compare raw KNN against adding sepal footprint and/or petal ratio.

    Each feature transformation operates row-wise using only predictor
    measurements, so no label data or test statistics leak into training.

    Returns
    -------
    dict
        Mapping of feature-set name to ``{"columns": list, "accuracy": float}``.
    """
    feature_sets = {
        "raw": (X_train.copy(), X_test.copy()),
        "raw_plus_sepal_footprint": (
            add_sepal_footprint(X_train),
            add_sepal_footprint(X_test),
        ),
        "raw_plus_petal_ratio": (
            add_petal_ratio(X_train),
            add_petal_ratio(X_test),
        ),
        "raw_plus_both": (
            add_petal_ratio(add_sepal_footprint(X_train)),
            add_petal_ratio(add_sepal_footprint(X_test)),
        ),
    }

    results = {}
    for name, (train_df, test_df) in feature_sets.items():
        model = make_model(n_neighbors=n_neighbors)
        model.fit(train_df, y_train)
        results[name] = {
            "columns": list(train_df.columns),
            "accuracy": float(evaluate(model, test_df, y_test)),
        }
    return results


def class_metrics_report(model, features, target, labels=VALID_SPECIES):
    """Compute precision, recall, F1, and support for each iris species.

    Parameters
    ----------
    model : fitted estimator
        Classifier exposing ``predict``.
    features : pandas.DataFrame
        Holdout predictor rows.
    target : pandas.Series or sequence
        Ground-truth species labels.
    labels : sequence of str, optional
        Ordered species labels to include in the report.

    Returns
    -------
    dict
        Contains ``per_class`` dict, ``total_support`` (int), ``accuracy``
        (float), and formatted ``text`` report.
    """
    label_list = list(labels)
    predictions = model.predict(features)
    precision, recall, f1, support = precision_recall_fscore_support(
        target, predictions, labels=label_list, zero_division=0
    )
    per_class = {}
    for label, prec, rec, f1_val, sup in zip(
        label_list, precision, recall, f1, support
    ):
        per_class[label] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1_val),
            "support": int(sup),
        }

    total_support = int(sum(int(val) for val in support))
    text = classification_report(
        target, predictions, labels=label_list, zero_division=0
    )
    return {
        "per_class": per_class,
        "total_support": total_support,
        "accuracy": float(accuracy_score(target, predictions)),
        "text": text,
    }


def format_vote_share(votes, total):
    """Format a neighbour vote fraction as a human-readable percentage.

    Example: ``format_vote_share(4, 5)`` returns
    ``"80% vote share (4/5 neighbours)"``.
    """
    if total <= 0:
        raise ValueError("Total neighbour count must be positive.")
    if votes < 0 or votes > total:
        raise ValueError("Votes must be between 0 and total neighbours.")
    percent = (votes / total) * 100.0
    if percent.is_integer():
        pct_text = f"{int(percent)}%"
    else:
        pct_text = f"{percent:.1f}%"
    return f"{pct_text} vote share ({votes}/{total} neighbours)"


def predict_with_votes(model, values, feature_names=FEATURES):
    """Predict a species and report the fraction of supporting neighbours.

    Works with either a fitted :class:`KNeighborsClassifier` or a
    :class:`Pipeline` whose final step is a :class:`KNeighborsClassifier`.

    Returns
    -------
    dict
        Keys: ``species``, ``votes``, ``n_neighbors``, ``vote_share``,
        ``vote_share_percent``, ``vote_display``, ``neighbor_counts``,
        and ``distances``.
    """
    columns = list(feature_names)
    row = list(values)
    if len(row) != len(columns):
        raise ValueError(
            f"Expected {len(columns)} measurements ({columns}), got {len(row)}."
        )
    sample = pd.DataFrame([row], columns=columns)

    if isinstance(model, Pipeline):
        transformed = model[:-1].transform(sample)
        estimator = model[-1]
        predicted = model.predict(sample)[0]
    else:
        transformed = sample
        estimator = model
        predicted = model.predict(sample)[0]

    distances, indices = estimator.kneighbors(transformed, return_distance=True)
    neighbor_labels = [
        estimator.classes_[int(estimator._y[idx])] for idx in indices[0]
    ]
    counts = Counter(neighbor_labels)
    total = len(neighbor_labels)
    winning_votes = counts.get(predicted, 0)
    vote_share = winning_votes / total if total else 0.0

    return {
        "species": str(predicted),
        "votes": int(winning_votes),
        "n_neighbors": int(total),
        "vote_share": float(vote_share),
        "vote_share_percent": float(vote_share * 100.0),
        "vote_display": format_vote_share(winning_votes, total),
        "neighbor_counts": dict(counts),
        "distances": [float(d) for d in distances[0]],
    }


def benchmark_neighbor_lookup(
    X_train, y_train, X_query, n_neighbors=5, repeats=20
):
    """Compare brute-force, kd_tree, and ball_tree KNN lookup times.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Training feature matrix of shape ``(n_train, n_features)``.
    y_train : pandas.Series
        Training labels.
    X_query : pandas.DataFrame
        Query rows to predict during timing.
    n_neighbors : int, optional
        Neighbour count ``k``.
    repeats : int, optional
        Number of timed predict passes per algorithm.

    Returns
    -------
    dict
        Contains ``training_size``, ``query_size``, ``repeats``,
        ``algorithms`` (per-algorithm timings and mismatch count vs brute),
        and ``tie_explanation``.
    """
    if repeats <= 0:
        raise ValueError("repeats must be a positive integer.")

    algorithms = ("brute", "kd_tree", "ball_tree")
    results = {}
    brute_predictions = None

    for algo in algorithms:
        fit_start = time.perf_counter()
        model = make_model(n_neighbors=n_neighbors, algorithm=algo)
        model.fit(X_train, y_train)
        fit_ms = (time.perf_counter() - fit_start) * 1000.0

        predict_start = time.perf_counter()
        preds = None
        for _ in range(repeats):
            preds = model.predict(X_query)
        predict_ms = ((time.perf_counter() - predict_start) / repeats) * 1000.0

        if algo == "brute":
            brute_predictions = preds
            mismatches = 0
        else:
            mismatches = int(
                sum(p != b for p, b in zip(preds, brute_predictions))
            )

        results[algo] = {
            "fit_time_ms": round(fit_ms, 4),
            "predict_time_ms": round(predict_ms, 4),
            "predictions_match_brute": mismatches == 0,
            "mismatch_count": mismatches,
        }

    tie_explanation = (
        "Brute force scans every training row in input order, whereas "
        "kd_tree and ball_tree traverse spatial partitions. When two "
        "training points lie at the exact same Euclidean distance (for "
        "example from duplicate measurements or floating-point rounding), "
        "different traversal orders can select different tied neighbours."
    )

    return {
        "training_size": int(len(X_train)),
        "query_size": int(len(X_query)),
        "repeats": int(repeats),
        "algorithms": results,
        "tie_explanation": tie_explanation,
    }


def tune_neighbors(
    X_train,
    y_train,
    candidates=(1, 3, 5, 7, 9, 11),
    n_splits=5,
    random_state=BASELINE_SEED,
    use_scaler=False,
):
    """Select k using stratified cross-validation strictly on training rows.

    Every candidate's fold scores, mean, and standard deviation are recorded
    before selecting ``best_k``. Holdout rows must not be passed here.

    Returns
    -------
    dict
        Contains ``best_k``, ``best_score``, ``results`` (list per k),
        ``n_splits``, ``random_state``, and ``use_scaler``.
    """
    if not candidates:
        raise ValueError("Provide at least one candidate value of k.")

    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    records = []
    for k in candidates:
        if k <= 0:
            raise ValueError(f"Candidate k must be positive, got {k}.")
        estimator = (
            make_scaled_knn_pipeline(n_neighbors=k)
            if use_scaler
            else make_model(n_neighbors=k)
        )
        fold_scores = cross_val_score(
            estimator, X_train, y_train, cv=cv, scoring="accuracy"
        )
        records.append(
            {
                "k": int(k),
                "fold_scores": [float(s) for s in fold_scores],
                "mean_accuracy": float(fold_scores.mean()),
                "std_accuracy": float(fold_scores.std()),
            }
        )

    best = max(records, key=lambda item: (item["mean_accuracy"], -item["k"]))
    return {
        "best_k": best["k"],
        "best_score": best["mean_accuracy"],
        "results": records,
        "n_splits": int(n_splits),
        "random_state": int(random_state),
        "use_scaler": bool(use_scaler),
    }


def make_decision_tree(max_depth=None, random_state=BASELINE_SEED):
    """Return an unfitted seeded DecisionTreeClassifier."""
    return DecisionTreeClassifier(
        max_depth=max_depth, random_state=random_state
    )


def compare_knn_and_tree(
    X_train,
    X_test,
    y_train,
    y_test,
    n_neighbors=5,
    max_depth=None,
    random_state=BASELINE_SEED,
):
    """Compare KNN and a seeded Decision Tree on identical flower splits.

    Both estimators are trained on ``(X_train, y_train)`` and evaluated on
    the exact same ``(X_test, y_test)`` specimens.
    """
    knn = make_model(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)

    tree = make_decision_tree(max_depth=max_depth, random_state=random_state)
    tree.fit(X_train, y_train)

    knn_metrics = class_metrics_report(knn, X_test, y_test)
    tree_metrics = class_metrics_report(tree, X_test, y_test)
    knn_preds = [str(p) for p in knn.predict(X_test)]
    tree_preds = [str(p) for p in tree.predict(X_test)]
    agreement = sum(a == b for a, b in zip(knn_preds, tree_preds))

    return {
        "n_test": int(len(X_test)),
        "random_state": int(random_state),
        "knn": {
            "model": knn,
            "accuracy": knn_metrics["accuracy"],
            "metrics": knn_metrics,
            "predictions": knn_preds,
        },
        "decision_tree": {
            "model": tree,
            "accuracy": tree_metrics["accuracy"],
            "metrics": tree_metrics,
            "predictions": tree_preds,
        },
        "agreement_count": int(agreement),
    }


def make_logistic_pipeline(random_state=BASELINE_SEED, max_iter=1000):
    """Build a scaled multiclass logistic regression Pipeline.

    Wrapping ``StandardScaler`` and ``LogisticRegression`` inside a
    ``Pipeline`` ensures scaling and classification are both fit inside
    each training fold during cross-validation.
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=max_iter, random_state=random_state
                ),
            ),
        ]
    )


def evaluate_logistic_baseline(
    X_train,
    X_test,
    y_train,
    y_test,
    n_splits=5,
    random_state=BASELINE_SEED,
):
    """Cross-validate and evaluate scaled multiclass logistic regression.

    During stratified CV on ``X_train``, the pipeline fits both the scaler
    and classifier independently inside every training fold before scoring
    the validation fold. Final metrics use the untouched ``X_test`` holdout.
    """
    pipeline = make_logistic_pipeline(random_state=random_state)
    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring="accuracy"
    )
    pipeline.fit(X_train, y_train)
    metrics = class_metrics_report(pipeline, X_test, y_test)
    return {
        "pipeline": pipeline,
        "cv_fold_scores": [float(s) for s in cv_scores],
        "cv_mean_accuracy": float(cv_scores.mean()),
        "cv_std_accuracy": float(cv_scores.std()),
        "holdout_accuracy": metrics["accuracy"],
        "metrics": metrics,
        "n_splits": int(n_splits),
        "random_state": int(random_state),
    }
