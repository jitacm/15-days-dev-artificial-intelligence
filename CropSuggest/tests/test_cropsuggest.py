
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from main import read_values


class TestCropSuggest(unittest.TestCase):

    def test_humidity_above_100_triggers_retry(self):
        inputs = ["1", "2", "3", "25", "105", "60", "6.5", "50"]

        with patch("builtins.input", side_effect=inputs):
            output = StringIO()
            with redirect_stdout(output):
                values = read_values()

        self.assertEqual(values[4], 60)
        self.assertIn("Humidity must be between 0 and 100%", output.getvalue())

    def test_negative_humidity_triggers_retry(self):
        inputs = ["1", "2", "3", "25", "-5", "70", "6.5", "50"]

        with patch("builtins.input", side_effect=inputs):
            output = StringIO()
            with redirect_stdout(output):
                values = read_values()

        self.assertEqual(values[4], 70)
        self.assertIn("Humidity must be between 0 and 100%", output.getvalue())

    def test_humidity_boundaries_are_accepted(self):
        for humidity in ["0", "100"]:
            inputs = ["1", "2", "3", "25", humidity, "6.5", "50"]

            with patch("builtins.input", side_effect=inputs):
                values = read_values()

            self.assertEqual(values[4], float(humidity))


if __name__ == "__main__":
    unittest.main()
