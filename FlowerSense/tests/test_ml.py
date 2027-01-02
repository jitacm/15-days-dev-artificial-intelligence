import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.load_data import DATA, FEATURES, LABELS, ROOT, clean_data, load_data, select_data
from src.predict import load_model, predict_details, sample_frame
from src.train import run_training, split_data


class FlowerSenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.results = run_training(output_root=cls.root)
        cls.metrics = cls.results["metrics"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_split_integrity(self):
        frame = clean_data(load_data())
        X, y = select_data(frame)
        a, b, c, d = split_data(X, y)
        self.assertEqual((len(a), len(b)), (119, 30))
        self.assertFalse(set(a.index) & set(b.index))
        self.assertFalse(set(map(tuple, a.to_numpy())) & set(map(tuple, b.to_numpy())))
        self.assertEqual(d.value_counts().to_dict(), dict.fromkeys(LABELS, 10))
        self.assertEqual(len(set(a.index) | set(b.index)), len(frame))
        self.assertTrue(a.equals(split_data(X, y)[0]))

    def test_raw_unchanged(self):
        self.assertEqual(hashlib.sha256(DATA.read_bytes()).hexdigest(), self.raw_hash)

    def test_scaling_fitted_on_training(self):
        model = self.results["model"]
        if "scale" in model.named_steps:
            scaler = model.named_steps["scale"]
            self.assertIsInstance(scaler, StandardScaler)
            np.testing.assert_allclose(scaler.mean_, self.results["X_train"].mean())
            self.assertEqual(scaler.n_samples_seen_, 119)

    def test_model_roundtrip_and_predictions(self):
        model = load_model(self.root / "models/flower_model.joblib")
        np.testing.assert_array_equal(model.predict(self.results["X_test"]), self.results["predictions"])
        for sample, expected in [([5.1, 3.5, 1.4, .2], LABELS[0]), ([6.0, 2.9, 4.5, 1.5], LABELS[1]), ([6.7, 3.0, 5.2, 2.3], LABELS[2])]:
            result = predict_details(model, sample)
            self.assertEqual(result["species"], expected)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)

    def test_inputs(self):
        for invalid in [[1, 2, 3], [1, 2, 3, 0], [1, 2, 3, -4], [1, 2, 3, np.nan], [1, 2, 3, np.inf], ["bad", 2, 3, 4]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sample_frame(invalid)

    def test_report_consistency(self):
        metrics = self.metrics
        cm = np.asarray(metrics["confusion_matrix"])
        self.assertEqual(cm.sum(), 30)
        self.assertEqual(np.trace(cm), metrics["test_correct"])
        self.assertAlmostEqual(np.trace(cm)/30, metrics["test_accuracy"])
        self.assertEqual(self.results["comparison"].iloc[0].model, metrics["selected_model"])
        self.assertEqual(len(self.results["comparison"]), 5)
        self.assertEqual(len(self.results["trials"]), 28)
        test = pd.read_csv(self.root / "data/processed/test.csv")
        self.assertEqual(len(test), 30)
        self.assertEqual(set(test.source_row), set(self.results["X_test"].index))

    def test_bad_data_rejected(self):
        frame = load_data()
        frame.loc[0, FEATURES[0]] = -1
        path = self.root / "bad.csv"
        frame.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            load_data(path)

if __name__ == "__main__":
    unittest.main()
