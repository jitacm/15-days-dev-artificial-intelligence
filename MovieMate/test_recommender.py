
import unittest
import pandas as pd

from recommender import search_movie


class TestMovieSearch(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame({
            "title": [
                "Paper Clock",
                "Spider-Man: Beyond",
                "The Paper Trail"
            ]
        })

    def test_mixed_case_search(self):
        result = search_movie(self.movies, "pApEr")

        self.assertEqual(
            result["title"].tolist(),
            ["Paper Clock", "The Paper Trail"]
        )

    def test_punctuation_search(self):
        result = search_movie(self.movies, "Spider-Man:")

        self.assertEqual(
            result["title"].tolist(),
            ["Spider-Man: Beyond"]
        )

    def test_empty_search(self):
        result = search_movie(self.movies, "   ")

        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()
