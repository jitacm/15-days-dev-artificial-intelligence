"""Standard-library unit tests for FlowerSense.

Run from the FlowerSense project root with:
    python -m unittest discover -s tests
"""

import ast
from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import unittest

try:
    import pandas as pd
    import sklearn  # noqa: F401

    HAS_ML_STACK = True
except ImportError:
    HAS_ML_STACK = False

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "dataset.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "FlowerSense.ipynb"
EXPECTED_FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
EXPECTED_SPECIES = ("Iris Setosa", "Iris Versicolor", "Iris Virginica")

if HAS_ML_STACK:
    import main as app_main
    from src.load_data import (
        FEATURES,
        TARGET,
        VALID_SPECIES,
        audit_measurements,
        find_repeated_flowers,
        format_audit_report,
        load_data,
        select_data,
        species_petal_length_ranges,
    )
    from src.predict import predict
    from src.train import (
        add_petal_ratio,
        add_sepal_footprint,
        benchmark_neighbor_lookup,
        class_metrics_report,
        compare_engineered_features,
        compare_knn_and_tree,
        compare_range_normalisation,
        compare_standard_scaling,
        compute_petal_ratio,
        compute_sepal_footprint,
        evaluate,
        evaluate_logistic_baseline,
        format_vote_share,
        make_model,
        predict_with_votes,
        split_data,
        tune_neighbors,
    )


def _load_source_symbols(rel_path, symbol_names, extra_globals=None):
    """Load pure-Python functions/constants from a project file.

    This allows standard-library tests to exercise the exact project code
    even when optional third-party ML packages are not installed.
    """
    source_path = ROOT / rel_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if node.name in symbol_names:
                selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in symbol_names:
                    selected.append(node)
                    break
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {
        "csv": csv,
        "dataclass": dataclass,
        "field": field,
        "datetime": datetime,
        "timezone": timezone,
        "math": math,
        "Path": Path,
        "FEATURES": list(EXPECTED_FEATURES),
        "VALID_SPECIES": EXPECTED_SPECIES,
        "DEFAULT_UNITS": "cm",
    }
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace


def _euclidean_knn_predict(train_points, train_labels, query, k=3):
    """Minimal reference Euclidean KNN used only for distance-fixture checks."""
    distances = [
        (math.sqrt(sum((a - b) ** 2 for a, b in zip(pt, query))), label)
        for pt, label in zip(train_points, train_labels)
    ]
    distances.sort(key=lambda item: item[0])
    top_labels = [label for _, label in distances[:k]]
    counts = Counter(top_labels)
    winner, votes = counts.most_common(1)[0]
    return winner, votes, k


class TestRawDatasetAndNotebook(unittest.TestCase):
    """Verify raw dataset integrity and notebook structure."""

    def test_raw_csv_schema_counts_and_ranges(self):
        with RAW_CSV.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(
                reader.fieldnames, EXPECTED_FEATURES + ["species"]
            )
            rows = list(reader)

        self.assertEqual(len(rows), 150)
        counts = Counter(row["species"] for row in rows)
        for species in EXPECTED_SPECIES:
            self.assertEqual(counts[species], 50)

        for row_idx, row in enumerate(rows):
            for col in EXPECTED_FEATURES:
                value = float(row[col])
                self.assertTrue(
                    math.isfinite(value) and value > 0,
                    f"Row {row_idx} field {col} invalid: {row[col]!r}",
                )

        # Species ranges must cover every labelled flower.
        for species in EXPECTED_SPECIES:
            petals = [
                float(row["petal_length"])
                for row in rows
                if row["species"] == species
            ]
            self.assertEqual(len(petals), 50)
            p_min, p_max = min(petals), max(petals)
            self.assertTrue(all(p_min <= val <= p_max for val in petals))

    def test_repeated_flower_count_preserves_original_rows(self):
        with RAW_CSV.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        key_counts = Counter(
            tuple(row[col] for col in EXPECTED_FEATURES + ["species"])
            for row in rows
        )
        repeated = {key: count for key, count in key_counts.items() if count > 1}
        self.assertEqual(len(rows), 150)
        self.assertEqual(len(repeated), 1)
        self.assertEqual(
            repeated[("5.8", "2.7", "5.1", "1.9", "Iris Virginica")], 2
        )

    def test_notebook_json_clean_and_syntax_valid(self):
        data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 20)

        for idx, cell in enumerate(data["cells"]):
            source = "".join(cell["source"])
            self.assertNotIn("/Users/", source)
            self.assertNotIn("C:\\", source)
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [], f"Stale output at cell {idx}")
                self.assertIsNone(
                    cell["execution_count"], f"Stale count at cell {idx}"
                )
                ast.parse(source, filename=f"notebook_cell_{idx}")


class TestPureHelpers(unittest.TestCase):
    """Test real pure-Python helpers from main.py and src/train.py."""

    @classmethod
    def setUpClass(cls):
        if HAS_ML_STACK:
            cls.main_ns = {
                "SPECIES_CARDS": app_main.SPECIES_CARDS,
                "build_prompts": app_main.build_prompts,
                "format_species_card": app_main.format_species_card,
                "prompt_for_value": app_main.prompt_for_value,
                "read_values": app_main.read_values,
                "read_measurements_from_csv": app_main.read_measurements_from_csv,
                "PredictionRecord": app_main.PredictionRecord,
                "PredictionLog": app_main.PredictionLog,
            }
            cls.train_ns = {
                "compute_petal_ratio": compute_petal_ratio,
                "compute_sepal_footprint": compute_sepal_footprint,
                "format_vote_share": format_vote_share,
            }
        else:
            cls.main_ns = _load_source_symbols(
                "main.py",
                {
                    "SPECIES_CARDS",
                    "build_prompts",
                    "format_species_card",
                    "prompt_for_value",
                    "read_values",
                    "read_measurements_from_csv",
                    "PredictionRecord",
                    "PredictionLog",
                },
            )
            cls.train_ns = _load_source_symbols(
                "src/train.py",
                {
                    "compute_petal_ratio",
                    "compute_sepal_footprint",
                    "format_vote_share",
                },
            )

    def test_input_schema_rename_preserves_order(self):
        renamed = [
            "outer_length",
            "outer_width",
            "inner_length",
            "inner_width",
        ]
        prompts = self.main_ns["build_prompts"](renamed)
        self.assertEqual(
            prompts,
            [
                "Outer length (cm)",
                "Outer width (cm)",
                "Inner length (cm)",
                "Inner width (cm)",
            ],
        )

    def test_blank_and_nonnumeric_prompt_recovery_in_place(self):
        inputs = iter(["5.1", "abc", "3.5", "", "   ", "1.4", "-0.5", "nan", "0.2"])
        messages = []
        values = self.main_ns["read_values"](
            feature_names=EXPECTED_FEATURES,
            input_fn=lambda _prompt: next(inputs),
            output_fn=messages.append,
        )
        self.assertEqual(values, [5.1, 3.5, 1.4, 0.2])
        joined = "\n".join(messages)
        self.assertIn("could not convert 'abc'", joined)
        self.assertIn("cannot be blank", joined)
        self.assertIn("greater than 0 cm", joined)
        self.assertIn("finite number", joined)

    def test_species_cards_cover_all_three_labels_with_sources(self):
        for species in EXPECTED_SPECIES:
            self.assertIn(species, self.main_ns["SPECIES_CARDS"])
            card_text = self.main_ns["format_species_card"](species)
            self.assertIn(species, card_text)
            self.assertIn("Source:", card_text)
            self.assertIn("http", card_text)
        with self.assertRaises(ValueError):
            self.main_ns["format_species_card"]("Iris Unknown")

    def test_measurement_import_handles_shuffled_csv_columns(self):
        shuffled_headers = [
            "petal_width",
            "species",
            "sepal_width",
            "petal_length",
            "sepal_length",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "shuffled.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=shuffled_headers)
                writer.writeheader()
                writer.writerow(
                    {
                        "petal_width": "0.2",
                        "species": "ignore-me",
                        "sepal_width": "3.5",
                        "petal_length": "1.4",
                        "sepal_length": "5.1",
                    }
                )
            rows = self.main_ns["read_measurements_from_csv"](
                csv_path, feature_names=EXPECTED_FEATURES
            )
        self.assertEqual(rows, [[5.1, 3.5, 1.4, 0.2]])

    def test_measurement_import_rejects_missing_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_col = Path(tmpdir) / "missing_col.csv"
            bad_col.write_text("sepal_length,sepal_width\n5.1,3.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.main_ns["read_measurements_from_csv"](bad_col)

            bad_val = Path(tmpdir) / "negative.csv"
            bad_val.write_text(
                "sepal_length,sepal_width,petal_length,petal_width\n"
                "5.1,-3.5,1.4,0.2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                self.main_ns["read_measurements_from_csv"](bad_val)
            self.assertIn("sepal_width", str(ctx.exception))

    def test_prediction_log_entries_are_independent(self):
        log = self.main_ns["PredictionLog"](feature_names=EXPECTED_FEATURES)
        first_values = [5.1, 3.5, 1.4, 0.2]
        second_values = [6.3, 3.3, 6.0, 2.5]
        log.add(first_values, "Iris Setosa", vote_share=1.0, vote_display="100%")
        first_values[0] = 99.9  # Mutate caller list after logging.
        log.add(second_values, "Iris Virginica", vote_share=0.8, vote_display="80%")
        self.assertEqual(log.records[0].measurements["sepal_length"], 5.1)
        self.assertEqual(log.records[1].measurements["sepal_length"], 6.3)
        self.assertEqual(log.records[0].units, "cm")
        self.assertEqual(log.records[1].units, "cm")

    def test_petal_ratio_zero_guard_and_sepal_footprint(self):
        compute_ratio = self.train_ns["compute_petal_ratio"]
        compute_area = self.train_ns["compute_sepal_footprint"]
        self.assertAlmostEqual(compute_ratio(4.0, 2.0), 2.0)
        self.assertEqual(compute_ratio(4.0, 0.0), 0.0)
        self.assertAlmostEqual(compute_area(5.0, 3.0), 15.0)
        with self.assertRaises(ValueError):
            compute_ratio(float("nan"), 2.0)

    def test_format_vote_share(self):
        fmt = self.train_ns["format_vote_share"]
        self.assertEqual(fmt(4, 5), "80% vote share (4/5 neighbours)")
        self.assertEqual(fmt(5, 5), "100% vote share (5/5 neighbours)")
        self.assertIn("66.7%", fmt(2, 3))
        with self.assertRaises(ValueError):
            fmt(6, 5)

    def test_distance_fixture_majority_flip_stdlib(self):
        points = [(0.0, 0.0), (0.2, 0.0), (5.0, 0.0), (5.2, 0.0)]
        labels = ["Iris Setosa", "Iris Setosa", "Iris Virginica", "Iris Virginica"]
        left_label, _, _ = _euclidean_knn_predict(points, labels, (1.0, 0.0), k=3)
        right_label, _, _ = _euclidean_knn_predict(points, labels, (4.0, 0.0), k=3)
        self.assertEqual(left_label, "Iris Setosa")
        self.assertEqual(right_label, "Iris Virginica")
        self.assertIn(left_label, EXPECTED_SPECIES)
        self.assertIn(right_label, EXPECTED_SPECIES)


@unittest.skipUnless(HAS_ML_STACK, "requires pandas and scikit-learn")
class TestMLWorkflow(unittest.TestCase):
    """End-to-end tests exercising pandas/scikit-learn pipeline code."""

    @classmethod
    def setUpClass(cls):
        cls.frame = load_data()
        cls.X, cls.y = select_data(cls.frame)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_data(
            cls.X, cls.y
        )
        cls.model = make_model()
        cls.model.fit(cls.X_train, cls.y_train)

    def test_measurement_audit_flags_negative_width_and_missing(self):
        bad = self.frame.iloc[:3].copy()
        bad.loc[1, "petal_width"] = -0.2
        bad.loc[2, "sepal_length"] = None
        issues = audit_measurements(bad)
        report = format_audit_report(issues)
        self.assertTrue(
            any(i["row"] == 1 and i["field"] == "petal_width" for i in issues)
        )
        self.assertTrue(
            any(i["row"] == 2 and i["field"] == "sepal_length" for i in issues)
        )
        self.assertIn("row 1", report)
        self.assertIn("petal_width", report)

    def test_species_label_and_baseline_accuracy(self):
        score = evaluate(self.model, self.X_test, self.y_test)
        self.assertEqual(score, 1.0)
        for fixture in (
            [5.1, 3.5, 1.4, 0.2],
            [6.0, 2.7, 4.5, 1.5],
            [6.7, 3.1, 5.6, 2.4],
        ):
            self.assertIn(predict(self.model, fixture), VALID_SPECIES)

    def test_species_ranges_and_repeated_rows_dataframe(self):
        ranges = species_petal_length_ranges(self.frame)
        self.assertEqual(int(ranges["count"].sum()), 150)
        repeated = find_repeated_flowers(self.frame)
        self.assertEqual(len(self.frame), 150)
        self.assertEqual(len(repeated), 1)
        self.assertEqual(int(repeated.loc[0, "occurrences"]), 2)

    def test_standard_scaler_fits_training_rows_only(self):
        result = compare_standard_scaling(
            self.X_train, self.X_test, self.y_train, self.y_test
        )
        for col in FEATURES:
            self.assertAlmostEqual(
                result["scaler_mean"][col],
                float(self.X_train[col].mean()),
                places=9,
            )

    def test_minmax_scaler_bounds_unchanged_by_extreme_test_value(self):
        extreme_test = self.X_test.copy()
        extreme_test.iloc[0, 0] = 9999.0
        result = compare_range_normalisation(
            self.X_train, extreme_test, self.y_train, self.y_test
        )
        for col in FEATURES:
            self.assertAlmostEqual(
                result["data_min"][col],
                float(self.X_train[col].min()),
                places=9,
            )
            self.assertAlmostEqual(
                result["data_max"][col],
                float(self.X_train[col].max()),
                places=9,
            )

    def test_engineered_features_no_mutation_or_target(self):
        with_ratio = add_petal_ratio(self.X_train)
        self.assertNotIn("petal_ratio", self.X_train.columns)
        self.assertIn("petal_ratio", with_ratio.columns)

        with_area = add_sepal_footprint(self.X_train)
        self.assertNotIn("sepal_footprint_cm2", self.X_train.columns)
        self.assertIn("sepal_footprint_cm2", with_area.columns)
        self.assertNotIn(TARGET, with_area.columns)

        cmp_res = compare_engineered_features(
            self.X_train, self.X_test, self.y_train, self.y_test
        )
        self.assertIn("raw_plus_sepal_footprint", cmp_res)
        self.assertIn("raw_plus_petal_ratio", cmp_res)

    def test_class_metrics_support_sums_to_test_size(self):
        report = class_metrics_report(self.model, self.X_test, self.y_test)
        self.assertEqual(report["total_support"], len(self.y_test))
        self.assertEqual(set(report["per_class"].keys()), set(VALID_SPECIES))

    def test_predict_with_votes_and_distance_fixture(self):
        train_df = pd.DataFrame(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0, 0.0],
                [5.1, 0.0, 0.0, 0.0],
                [5.2, 0.0, 0.0, 0.0],
            ],
            columns=FEATURES,
        )
        train_y = pd.Series(
            [
                "Iris Setosa",
                "Iris Setosa",
                "Iris Setosa",
                "Iris Virginica",
                "Iris Virginica",
                "Iris Virginica",
            ]
        )
        clf = make_model(n_neighbors=3)
        clf.fit(train_df, train_y)
        left = predict_with_votes(clf, [0.5, 0.0, 0.0, 0.0])
        right = predict_with_votes(clf, [4.8, 0.0, 0.0, 0.0])
        self.assertEqual(left["species"], "Iris Setosa")
        self.assertEqual(right["species"], "Iris Virginica")

    def test_neighbor_lookup_benchmark(self):
        bench = benchmark_neighbor_lookup(
            self.X_train, self.y_train, self.X_test, repeats=5
        )
        self.assertEqual(bench["training_size"], len(self.X_train))
        self.assertEqual(
            set(bench["algorithms"].keys()), {"brute", "kd_tree", "ball_tree"}
        )
        self.assertIn("tied", bench["tie_explanation"].lower())

    def test_tune_neighbors_records_all_candidates_on_train(self):
        candidates = (1, 3, 5, 7)
        tuned = tune_neighbors(self.X_train, self.y_train, candidates=candidates)
        self.assertEqual([r["k"] for r in tuned["results"]], list(candidates))
        self.assertIn(tuned["best_k"], candidates)
        for item in tuned["results"]:
            self.assertEqual(len(item["fold_scores"]), tuned["n_splits"])

    def test_compare_knn_and_tree_same_specimens(self):
        cmp_res = compare_knn_and_tree(
            self.X_train, self.X_test, self.y_train, self.y_test
        )
        self.assertEqual(cmp_res["n_test"], len(self.y_test))
        self.assertEqual(
            len(cmp_res["knn"]["predictions"]), len(self.y_test)
        )
        self.assertEqual(
            len(cmp_res["decision_tree"]["predictions"]), len(self.y_test)
        )

    def test_logistic_baseline_pipeline_cv(self):
        res = evaluate_logistic_baseline(
            self.X_train, self.X_test, self.y_train, self.y_test
        )
        self.assertEqual(len(res["cv_fold_scores"]), res["n_splits"])
        self.assertIn("scaler", res["pipeline"].named_steps)
        self.assertIn("model", res["pipeline"].named_steps)

    def test_update_specimen_point_holds_fixed_dimensions(self):
        base = [5.8, 3.0, 1.4, 0.2]
        res_low = app_main.update_specimen_point(
            self.model, base, x_value=1.4, y_value=0.2
        )
        res_high = app_main.update_specimen_point(
            self.model, base, x_value=6.0, y_value=2.3
        )
        self.assertEqual(res_low["species"], "Iris Setosa")
        self.assertEqual(res_high["species"], "Iris Virginica")
        # Sepal dimensions stayed unchanged.
        self.assertEqual(res_low["values"][:2], [5.8, 3.0])
        self.assertEqual(res_high["values"][:2], [5.8, 3.0])


if __name__ == "__main__":
    unittest.main()
