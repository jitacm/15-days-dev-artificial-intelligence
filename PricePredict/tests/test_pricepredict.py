
import unittest
import pandas as pd

from src.load_data import FEATURES, select_data
from src.predict import predict


class TestPricePredict(unittest.TestCase):

    def test_feature_order(self):
        expected = [
            "area",
            "bedrooms",
            "bathrooms",
            "stories",
            "parking"
        ]
        self.assertEqual(FEATURES, expected)

    def test_select_data_column_order(self):
        frame = pd.DataFrame({
            "area": [3000],
            "bedrooms": [3],
            "bathrooms": [2],
            "stories": [2],
            "parking": [1],
            "price": [5000000]
        })

        features, target = select_data(frame)

        self.assertEqual(list(features.columns), FEATURES)
        self.assertEqual(target.name, "price")

    def test_prediction_receives_correct_column_order(self):
        class DummyModel:
            def predict(self, data):
                self.received_columns = list(data.columns)
                return [1000000]

        model = DummyModel()
        predict(model, [3000, 3, 2, 2, 1])

        self.assertEqual(model.received_columns, FEATURES)


if __name__ == "__main__":
    unittest.main()
