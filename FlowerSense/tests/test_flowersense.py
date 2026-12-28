
import unittest

from src.load_data import load_data, select_data
from src.train import split_data, make_model
from src.predict import predict


class TestFlowerSense(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        frame = load_data()
        features, target = select_data(frame)

        X_train, _, y_train, _ = split_data(features, target)

        cls.model = make_model()
        cls.model.fit(X_train, y_train)

    def test_setosa_prediction(self):
        result = predict(self.model, [5.1, 3.5, 1.4, 0.2])
        self.assertEqual(result, "Iris Setosa")

    def test_versicolor_prediction(self):
        result = predict(self.model, [7.0, 3.2, 4.7, 1.4])
        self.assertEqual(result, "Iris Versicolor")

    def test_virginica_prediction(self):
        result = predict(self.model, [6.3, 3.3, 6.0, 2.5])
        self.assertEqual(result, "Iris Virginica")

    def test_valid_species_label(self):
        result = predict(self.model, [5.1, 3.5, 1.4, 0.2])

        valid_labels = {
            "Iris Setosa",
            "Iris Versicolor",
            "Iris Virginica"
        }

        self.assertIn(result, valid_labels)


if __name__ == "__main__":
    unittest.main()
