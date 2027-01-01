import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from train_model import benchmark

class TrainingTests(unittest.TestCase):
    def test_benchmark_and_artifact(self):
        report, model, test = benchmark()
        self.assertEqual(report["test_rows"], 440)
        self.assertEqual(len(report["features"]), 7)
        self.assertNotIn(report["target"], report["features"])
        self.assertIn(report["selected"], report["candidates"])
        self.assertEqual(report["folds"], 5)
        self.assertFalse(set(report["train_indices"]) & set(report["test_indices"]))
        self.assertEqual(len(set(report["train_indices"]) | set(report["test_indices"])), 2200)
        self.assertEqual(model.training_metadata_["features"], list(test.columns))
        self.assertEqual(report["selected"], max(report["candidates"], key=lambda k: report["candidates"][k]["macro_f1_mean"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            np.testing.assert_array_equal(model.predict(test), joblib.load(path).predict(test))
