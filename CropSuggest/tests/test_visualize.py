import tempfile
import unittest
from pathlib import Path
from visualize import generate
from src.load_data import DATA

class ReportTests(unittest.TestCase):
    def test_reports(self):
        original = DATA.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            summary = generate(directory)
            self.assertEqual(summary["test_rows"], 440)
            self.assertEqual(summary["missing"], 0)
            self.assertEqual(summary["duplicates"], 0)
            self.assertEqual(len(summary["labels"]), 22)
            self.assertEqual(sum(summary["class_counts"].values()), 2200)
            self.assertAlmostEqual(summary["accuracy"], 0.9795454545454545)
            for name in ['correlation', 'class_counts', 'feature_distributions', 'confusion_matrix']:
                self.assertGreater((Path(directory) / (name + ".png")).stat().st_size, 100)
            self.assertTrue((Path(directory) / "summary.json").is_file())
            self.assertEqual(sum(map(sum, summary["confusion_matrix"])), 440)
        self.assertEqual(DATA.read_bytes(), original)
