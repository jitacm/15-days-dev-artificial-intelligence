"""Run FlowerSense from a terminal."""

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path

from src.load_data import (
    FEATURES,
    SPECIES_COLORS,
    VALID_SPECIES,
    audit_measurements,
    format_audit_report,
    load_data,
    select_data,
)
from src.predict import predict
from src.train import (
    benchmark_neighbor_lookup,
    class_metrics_report,
    compare_engineered_features,
    compare_knn_and_tree,
    compare_range_normalisation,
    compare_standard_scaling,
    evaluate,
    evaluate_logistic_baseline,
    make_model,
    predict_with_votes,
    split_data,
    tune_neighbors,
)

DEFAULT_UNITS = "cm"

SPECIES_CARDS = {
    "Iris Setosa": {
        "scientific_name": "Iris setosa Pallas ex Link",
        "common_name": "Beach-head iris",
        "description": (
            "Dark blue-violet to red-purple flowers with large outer sepals "
            "(about 4-6 cm long, 3-5 cm wide) and strongly reduced, narrow "
            "inner petals (about 1-2 cm long, 0.3-0.4 cm wide) tipped with a "
            "short bristle. Native to northern wet meadows, ponds, and "
            "coastal habitats in Alaska, eastern Canada, and parts of Asia."
        ),
        "source_title": "Flora of North America (eFloras.org)",
        "source_url": (
            "http://www.efloras.org/florataxon.aspx"
            "?flora_id=1&taxon_id=200028212"
        ),
    },
    "Iris Versicolor": {
        "scientific_name": "Iris versicolor Linnaeus",
        "common_name": "Blue flag",
        "description": (
            "Violet-blue (rarely white) flowers with outer sepals about "
            "4-7.2 cm long and 1.8-4 cm wide bearing a pubescent greenish or "
            "greenish-yellow signal surrounded by purple-veined white. Inner "
            "petals are shorter (2-5 cm long, 0.5-2 cm wide). Common in "
            "marshes and shores across central and eastern North America."
        ),
        "source_title": "Flora of North America (eFloras.org)",
        "source_url": (
            "http://www.efloras.org/florataxon.aspx"
            "?flora_id=1&taxon_id=200028227"
        ),
    },
    "Iris Virginica": {
        "scientific_name": "Iris virginica Linnaeus",
        "common_name": "Southern blue flag (Virginia iris)",
        "description": (
            "Lavender to violet flowers with spreading outer sepals about "
            "4-8.4 cm long and 1.6-4 cm wide featuring a green median claw "
            "bordered by a finely pubescent yellow signal patch. Inner "
            "petals measure roughly 3-7 cm long and 1-3 cm wide. Found in "
            "wet habitats across the southern and eastern United States."
        ),
        "source_title": "Flora of North America (eFloras.org)",
        "source_url": (
            "http://www.efloras.org/florataxon.aspx"
            "?flora_id=1&taxon_id=242101722"
        ),
    },
}


def build_prompts(feature_names=FEATURES, units=DEFAULT_UNITS):
    """Generate ordered terminal prompts directly from measurement names.

    Examples
    --------
    >>> build_prompts(["sepal_length", "petal_width"])
    ['Sepal length (cm)', 'Petal width (cm)']
    """
    prompts = []
    for name in feature_names:
        label = str(name).replace("_", " ").strip()
        if label:
            label = label[0].upper() + label[1:]
        prompts.append(f"{label} ({units})")
    return prompts


PROMPTS = build_prompts(FEATURES)


def format_species_card(species):
    """Return a short sourced description card for a predicted species."""
    if species not in SPECIES_CARDS:
        raise ValueError(
            f"Unknown species label {species!r}. "
            f"Expected one of: {', '.join(VALID_SPECIES)}."
        )
    card = SPECIES_CARDS[species]
    return (
        f"Species card — {species} ({card['common_name']})\n"
        f"  Scientific name: {card['scientific_name']}\n"
        f"  Description: {card['description']}\n"
        f"  Source: {card['source_title']} — {card['source_url']}"
    )


def prompt_for_value(prompt, input_fn=input, output_fn=print):
    """Read one positive finite measurement in centimetres, retrying in place.

    Blank, nonnumeric, non-finite, or nonpositive entries display an
    actionable error message and re-prompt for the same measurement.
    """
    while True:
        raw = input_fn(f"{prompt}: ")
        stripped = raw.strip()
        if not stripped:
            output_fn(
                f"Invalid entry for {prompt}: value cannot be blank. "
                "Please enter a positive number in centimetres (e.g. 1.4)."
            )
            continue
        try:
            value = float(stripped)
        except ValueError:
            output_fn(
                f"Invalid entry for {prompt}: could not convert {raw!r} to a "
                "number. Please enter a positive number in centimetres."
            )
            continue
        if not math.isfinite(value):
            output_fn(
                f"Invalid entry for {prompt}: please use a finite number."
            )
            continue
        if value <= 0:
            output_fn(
                f"Invalid entry for {prompt}: measurement must be greater "
                "than 0 cm."
            )
            continue
        return value


def read_values(feature_names=FEATURES, input_fn=input, output_fn=print):
    """Collect positive finite measurements (cm) in predictor column order."""
    prompts = build_prompts(feature_names)
    output_fn(
        "Enter the four iris measurements in centimetres (cm), "
        "in the order shown below:"
    )
    values = []
    for prompt in prompts:
        values.append(
            prompt_for_value(prompt, input_fn=input_fn, output_fn=output_fn)
        )
    return values


def read_measurements_from_csv(path, feature_names=FEATURES):
    """Read specimen measurement rows from CSV strictly by column name.

    Shuffling the CSV column order does not alter the returned measurement
    order, which always matches ``feature_names``.

    Returns
    -------
    list[list[float]]
        Each inner list contains measurements ordered like ``feature_names``.
    """
    columns = list(feature_names)
    csv_path = Path(path)
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{csv_path}' has no header row.")
        missing = [col for col in columns if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV file '{csv_path}' is missing required columns: {missing}"
            )
        for row_number, raw_row in enumerate(reader, start=1):
            values = []
            for column in columns:
                raw_text = (raw_row.get(column) or "").strip()
                if not raw_text:
                    raise ValueError(
                        f"Row {row_number}, field '{column}': blank value."
                    )
                try:
                    value = float(raw_text)
                except ValueError as error:
                    raise ValueError(
                        f"Row {row_number}, field '{column}': "
                        f"could not convert {raw_text!r} to a number."
                    ) from error
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"Row {row_number}, field '{column}': "
                        f"expected a positive finite number, got {value!r}."
                    )
                values.append(value)
            rows.append(values)
    if not rows:
        raise ValueError(f"CSV file '{csv_path}' contains no specimen rows.")
    return rows


@dataclass
class PredictionRecord:
    """Single logged FlowerSense prediction with independent measurements."""

    measurements: dict
    species: str
    units: str = DEFAULT_UNITS
    vote_share: float = None
    vote_display: str = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self):
        """Return a flat dictionary copy suitable for CSV or JSON export."""
        row = {key: float(val) for key, val in self.measurements.items()}
        row["units"] = self.units
        row["predicted_species"] = self.species
        if self.vote_share is not None:
            row["vote_share"] = round(float(self.vote_share), 4)
        if self.vote_display is not None:
            row["vote_display"] = self.vote_display
        row["timestamp"] = self.timestamp
        return row


class PredictionLog:
    """Optional in-memory log preserving independent session predictions."""

    def __init__(self, feature_names=FEATURES, units=DEFAULT_UNITS):
        self.feature_names = list(feature_names)
        self.units = units
        self.records = []

    def add(self, values, species, vote_share=None, vote_display=None):
        """Append a prediction while copying measurement values."""
        if isinstance(values, dict):
            measurements = {
                col: float(values[col]) for col in self.feature_names
            }
        else:
            row = list(values)
            if len(row) != len(self.feature_names):
                raise ValueError(
                    f"Expected {len(self.feature_names)} measurements, "
                    f"got {len(row)}."
                )
            measurements = {
                col: float(val) for col, val in zip(self.feature_names, row)
            }
        record = PredictionRecord(
            measurements=dict(measurements),
            species=str(species),
            units=self.units,
            vote_share=vote_share,
            vote_display=vote_display,
        )
        self.records.append(record)
        return record

    def to_csv(self, output_path):
        """Write logged records to a CSV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = self.feature_names + [
            "units",
            "predicted_species",
            "vote_share",
            "vote_display",
            "timestamp",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record.to_dict())
        return path


def update_specimen_point(
    model,
    base_values,
    x_value,
    y_value,
    x_feature="petal_length",
    y_feature="petal_width",
    feature_names=FEATURES,
):
    """Update two specimen coordinates while holding other dimensions fixed.

    Returns
    -------
    dict
        Contains ``values`` (list in ``feature_names`` order),
        ``species``, and vote details from :func:`predict_with_votes`.
    """
    columns = list(feature_names)
    if x_feature not in columns or y_feature not in columns:
        raise ValueError(
            f"Interactive axes must be among {columns}."
        )
    if x_feature == y_feature:
        raise ValueError("x_feature and y_feature must be different columns.")

    updated = [float(val) for val in base_values]
    updated[columns.index(x_feature)] = float(x_value)
    updated[columns.index(y_feature)] = float(y_value)
    vote_info = predict_with_votes(model, updated, feature_names=columns)
    return {"values": updated, **vote_info}


def launch_interactive_plot(
    model,
    X_train,
    y_train,
    fixed_values=None,
    x_feature="petal_length",
    y_feature="petal_width",
    feature_names=FEATURES,
):
    """Open an interactive Matplotlib plot to move a specimen point.

    Click or drag inside the axes to change ``x_feature`` and ``y_feature``
    while keeping the remaining two measurements fixed. The plot title and
    point colour update immediately with the predicted species and vote share.
    """
    import matplotlib.pyplot as plt

    columns = list(feature_names)
    if fixed_values is None:
        base_values = [float(X_train[col].median()) for col in columns]
    else:
        base_values = [float(val) for val in fixed_values]

    state = {"values": list(base_values), "dragging": False}
    x_idx = columns.index(x_feature)
    y_idx = columns.index(y_feature)
    prompts = dict(zip(columns, build_prompts(columns)))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for species in VALID_SPECIES:
        mask = y_train == species
        ax.scatter(
            X_train.loc[mask, x_feature],
            X_train.loc[mask, y_feature],
            label=species,
            color=SPECIES_COLORS[species],
            alpha=0.75,
        )

    initial = update_specimen_point(
        model,
        state["values"],
        state["values"][x_idx],
        state["values"][y_idx],
        x_feature=x_feature,
        y_feature=y_feature,
        feature_names=columns,
    )
    marker = ax.scatter(
        [state["values"][x_idx]],
        [state["values"][y_idx]],
        s=180,
        marker="*",
        edgecolors="black",
        linewidths=1.2,
        color=SPECIES_COLORS.get(initial["species"], "#333333"),
        label="Specimen (drag/click)",
        zorder=5,
    )

    ax.set_xlabel(prompts[x_feature])
    ax.set_ylabel(prompts[y_feature])
    ax.legend(loc="best")

    def _refresh_display(result):
        state["values"] = list(result["values"])
        x_coord = state["values"][x_idx]
        y_coord = state["values"][y_idx]
        marker.set_offsets([[x_coord, y_coord]])
        marker.set_facecolor(SPECIES_COLORS.get(result["species"], "#333333"))
        fixed_summary = ", ".join(
            f"{col}={state['values'][idx]:.2f}"
            for idx, col in enumerate(columns)
            if idx not in (x_idx, y_idx)
        )
        ax.set_title(
            f"Predicted: {result['species']} ({result['vote_display']})\n"
            f"{x_feature}={x_coord:.2f} cm, {y_feature}={y_coord:.2f} cm | "
            f"Fixed: {fixed_summary} cm"
        )
        fig.canvas.draw_idle()

    def _handle_coords(event):
        if event.inaxes is not ax or event.xdata is None or event.ydata is None:
            return
        if event.xdata <= 0 or event.ydata <= 0:
            return
        result = update_specimen_point(
            model,
            state["values"],
            event.xdata,
            event.ydata,
            x_feature=x_feature,
            y_feature=y_feature,
            feature_names=columns,
        )
        _refresh_display(result)

    def _on_press(event):
        if event.inaxes is ax and event.button == 1:
            state["dragging"] = True
            _handle_coords(event)

    def _on_motion(event):
        if state["dragging"]:
            _handle_coords(event)

    def _on_release(_event):
        state["dragging"] = False

    _refresh_display(initial)
    fig.canvas.mpl_connect("button_press_event", _on_press)
    fig.canvas.mpl_connect("motion_notify_event", _on_motion)
    fig.canvas.mpl_connect("button_release_event", _on_release)
    plt.tight_layout()
    plt.show()
    return state["values"]


def print_comparisons(X_train, X_test, y_train, y_test, model):
    """Display preprocessing, feature, metric, benchmark, and model checks."""
    print("\n--- Evaluation & Model Comparisons (same 30 holdout rows) ---")

    std_cmp = compare_standard_scaling(X_train, X_test, y_train, y_test)
    print(
        f"StandardScaler KNN accuracy: {std_cmp['scaled_accuracy']:.2%} "
        f"(training-fitted means: { {k: round(v, 3) for k, v in std_cmp['scaler_mean'].items()} })"
    )

    mm_cmp = compare_range_normalisation(X_train, X_test, y_train, y_test)
    print(
        f"MinMaxScaler KNN accuracy:   {mm_cmp['normalised_accuracy']:.2%} "
        f"(training mins: { {k: round(v, 2) for k, v in mm_cmp['data_min'].items()} })"
    )

    feat_cmp = compare_engineered_features(X_train, X_test, y_train, y_test)
    print("Feature engineering comparison:")
    for name, info in feat_cmp.items():
        print(f"  {name}: {info['accuracy']:.2%} ({len(info['columns'])} cols)")

    metrics = class_metrics_report(model, X_test, y_test)
    print(f"\nPer-class metrics (total support: {metrics['total_support']}):")
    print(metrics["text"])

    bench = benchmark_neighbor_lookup(X_train, y_train, X_test)
    print(
        f"Neighbour lookup benchmark (train={bench['training_size']}, "
        f"query={bench['query_size']}, repeats={bench['repeats']}):"
    )
    for algo, stats in bench["algorithms"].items():
        print(
            f"  {algo}: fit={stats['fit_time_ms']:.3f} ms, "
            f"predict={stats['predict_time_ms']:.3f} ms, "
            f"mismatches_vs_brute={stats['mismatch_count']}"
        )
    print(f"  Note: {bench['tie_explanation']}")

    tuning = tune_neighbors(X_train, y_train)
    print(
        f"\nStratified CV tuning ({tuning['n_splits']}-fold on training rows): "
        f"best k={tuning['best_k']} ({tuning['best_score']:.2%})"
    )
    for item in tuning["results"]:
        print(
            f"  k={item['k']:>2}: mean={item['mean_accuracy']:.2%}, "
            f"std={item['std_accuracy']:.2%}"
        )

    tree_cmp = compare_knn_and_tree(X_train, X_test, y_train, y_test)
    print(
        f"\nKNN vs DecisionTree (seed={tree_cmp['random_state']}, "
        f"same {tree_cmp['n_test']} rows): "
        f"KNN={tree_cmp['knn']['accuracy']:.2%}, "
        f"Tree={tree_cmp['decision_tree']['accuracy']:.2%}, "
        f"agreement={tree_cmp['agreement_count']}/{tree_cmp['n_test']}"
    )

    log_cmp = evaluate_logistic_baseline(X_train, X_test, y_train, y_test)
    print(
        f"Scaled LogisticRegression ({log_cmp['n_splits']}-fold CV inside "
        f"Pipeline): CV={log_cmp['cv_mean_accuracy']:.2%} "
        f"(+/- {log_cmp['cv_std_accuracy']:.2%}), "
        f"holdout={log_cmp['holdout_accuracy']:.2%}"
    )


def parse_args(argv=None):
    """Parse optional CLI arguments while keeping bare `python main.py` simple."""
    parser = argparse.ArgumentParser(
        description="FlowerSense iris species classification terminal app."
    )
    parser.add_argument(
        "--csv",
        help="Path to a CSV file of specimen measurements (read by column name).",
    )
    parser.add_argument(
        "--save-records",
        help="Optional CSV path to write session prediction records.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Print the full measurement audit report for the dataset.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Print scaling, feature, metric, benchmark, and model comparisons.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open an interactive Matplotlib plot to move a specimen point.",
    )
    return parser.parse_args(argv)


def _display_prediction(model, values, log):
    """Predict, display vote share + sourced card, and record the entry."""
    vote_info = predict_with_votes(model, values)
    answer = predict(model, values)
    print(f"Predicted species: {answer}")
    print(f"Neighbour vote: {vote_info['vote_display']}")
    print(format_species_card(answer))
    log.add(
        values,
        answer,
        vote_share=vote_info["vote_share"],
        vote_display=vote_info["vote_display"],
    )
    return answer


def main(argv=None):
    """Run the FlowerSense terminal workflow."""
    args = parse_args(argv)
    print("FlowerSense | Flower species classification")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))

    issues = audit_measurements(frame)
    if args.audit or issues:
        print(format_audit_report(issues))

    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target)
    model = make_model()
    model.fit(X_train, y_train)
    score = evaluate(model, X_test, y_test)
    print(f"Accuracy: {score:.2%}")

    if args.compare:
        print_comparisons(X_train, X_test, y_train, y_test, model)

    if args.interactive:
        launch_interactive_plot(model, X_train, y_train)
        return

    log = PredictionLog(feature_names=FEATURES)
    if args.csv:
        specimens = read_measurements_from_csv(args.csv, feature_names=FEATURES)
        print(f"Loaded {len(specimens)} specimen(s) from {args.csv}")
        for idx, values in enumerate(specimens, start=1):
            print(f"\nSpecimen {idx}: {dict(zip(FEATURES, values))}")
            _display_prediction(model, values, log)
    else:
        values = read_values(feature_names=FEATURES)
        _display_prediction(model, values, log)

    if args.save_records and log.records:
        saved_path = log.to_csv(args.save_records)
        print(f"\nSaved {len(log.records)} prediction record(s) to {saved_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
