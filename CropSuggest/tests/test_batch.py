"""Check file input with temporary CSV files."""
import tempfile
import unittest
from pathlib import Path

from src.batch import predict_readings, read_readings
from src.load_data import load_data, select_data
from src.predict import predict
from src.train import make_model, split_data

HEADER = "N,P,K,temperature,humidity,ph,rainfall\n"
RICE = "85,45,40,24,80,6.5,205\n"


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X_train, _, y_train, _ = split_data(*select_data(load_data()))
        cls.model = make_model().fit(X_train, y_train)

    def read(self, text, encoding="utf-8"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "readings.csv"
            path.write_text(text, encoding=encoding)
            return read_readings(path)

    def test_predictions_match_single_readings(self):
        features, _ = select_data(load_data())
        rows = features.iloc[::200].values.tolist()
        text = HEADER + "".join(",".join(map(str, row)) + "\n" for row in rows)
        readings, problems = self.read(text)
        self.assertEqual(problems, [])
        self.assertEqual([crop for _, crop in predict_readings(self.model, readings)],
                         [predict(self.model, row) for row in rows])

    def test_columns_are_matched_by_name(self):
        text = "field, rainfall,ph,humidity,temperature,K,P,N\nnorth,205,6.5,80,24,40,45,85\n"
        readings, _ = self.read(text, encoding="utf-8-sig")
        self.assertEqual(readings, [(2, [85, 45, 40, 24, 80, 6.5, 205])])

    def test_bad_rows_are_reported_and_good_rows_kept(self):
        bad = {
            "85,45,40,24,,6.5,205": "humidity is blank",
            "85,45,40,24,80,acid,205": "ph is not a number",
            "85,45,40,inf,80,6.5,205": "temperature is not a finite number",
            "85,45,40,24,105,6.5,205": "humidity is above 100",
            "85,45,40,24,80,14.1,205": "ph is above 14",
            "-1,45,40,24,80,6.5,205": "N is below 0",
            "85,45,40": "temperature is blank",
            "85,45,40,24,80,6.5,205,9": "row has more values than the header",
        }
        readings, problems = self.read(HEADER + RICE + "\n".join(bad) + "\n" + RICE)
        self.assertEqual([line for line, _ in readings], [2, 11])
        self.assertEqual(problems, list(enumerate(bad.values(), start=3)))

    def test_limits_are_inclusive(self):
        readings, problems = self.read(HEADER + "0,0,0,-5,0,0,0\n0,0,0,50,100,14,0\n")
        self.assertEqual((len(readings), problems), (2, []))

    def test_unusable_files_are_refused(self):
        for text, reason in ((HEADER.replace("ph,", ""), "missing columns: ph"),
                             ("", "missing columns: N, P"),
                             (HEADER.replace("K", "N"), "missing columns: K"),
                             (HEADER.strip() + ",ph\n", "repeats columns: ph"),
                             (HEADER, "no readings")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.read(text)

    def test_no_valid_rows_gives_no_predictions(self):
        self.assertEqual(predict_readings(self.model, []), [])


if __name__ == "__main__":
    unittest.main()
