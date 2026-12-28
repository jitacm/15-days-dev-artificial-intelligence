"""Batch prediction tests with fictional listings."""
import tempfile
import unittest
from pathlib import Path

from src.batch import predict_listings, read_listings
from src.load_data import load_data, select_data
from src.predict import predict
from src.train import make_model, split_data

HEADER = "area,bedrooms,bathrooms,stories,parking\n"


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features, target = select_data(load_data())
        X_train, _, y_train, _ = split_data(features, target)
        cls.model = make_model().fit(X_train, y_train)

    def read(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "listings.csv"
            path.write_text(text, encoding="utf-8")
            return read_listings(path)

    def run_batch(self, text):
        return predict_listings(self.model, self.read(text))

    def test_matches_single_predictions_in_input_order(self):
        rows = [[7420, 4, 3, 2, 3], [3000, 2, 1, 1, 0], [5000, 3, 2, 2, 1]]
        lines = [",".join(map(str, row)) for row in rows]
        result = self.run_batch(HEADER + "\n".join(lines))
        self.assertEqual(result["row"].tolist(), [1, 2, 3])
        for row, estimate in zip(rows, result["estimated_price"]):
            self.assertAlmostEqual(estimate, predict(self.model, row), places=4)

    def test_columns_are_matched_by_name(self):
        result = self.run_batch(
            "id,parking,stories,bathrooms,bedrooms,area\nA1,3,2,3,4,7420\n"
        )
        expected = predict(self.model, [7420, 4, 3, 2, 3])
        self.assertAlmostEqual(result["estimated_price"][0], expected, places=4)

    def test_invalid_rows_are_reported_and_keep_their_place(self):
        result = self.run_batch(
            HEADER + "7420,4,3,2,3\n,4,3,2,3\nbig,4,3,2,3\n"
            "0,4,3,2,3\n7420,-1,3,2,inf\n7420,4,3,2,3\n"
        )
        self.assertEqual(result["problem"].tolist(), [
            "",
            "area is missing",
            "area is not a finite number",
            "area is out of range",
            "bedrooms is out of range; parking is not a finite number",
            "",
        ])
        self.assertEqual(
            result["estimated_price"].isna().tolist(),
            [False, True, True, True, True, False],
        )

    def test_all_rows_invalid(self):
        result = self.run_batch(HEADER + "x,4,3,2,3\n")
        self.assertTrue(result["estimated_price"].isna().all())

    def test_missing_column_and_empty_table(self):
        with self.assertRaisesRegex(ValueError, "parking"):
            self.read("area,bedrooms,bathrooms,stories\n7420,4,3,2\n")
        with self.assertRaisesRegex(ValueError, "no rows"):
            self.read(HEADER)


if __name__ == "__main__":
    unittest.main()
