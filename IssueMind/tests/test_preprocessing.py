"""Original regression checks, converted from pytest functions to unittest."""
import tempfile
from pathlib import Path
import unittest
from src.preprocessing import clean
from src.data_loader import load

class PreprocessingTests(unittest.TestCase):
    def test_case(self):
        self.assertEqual(clean(" HéLLo,   A! "), "héllo a")
    def test_missing(self):
        self.assertEqual(clean(None,float("nan"),"yes"),"yes")
    def test_schema(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for file in ["issues","duplicate_pairs"]:(p/(file+".csv")).write_text("x\n1")
            with self.assertRaises(ValueError):load(p)
