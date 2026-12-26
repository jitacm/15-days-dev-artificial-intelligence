
import unittest
import pandas as pd

from recommender import search_movie


class TestSearchMovie(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame({
            "title": [
                "The Dark Knight",
                "Spider-Man",
                "Iron-Man",
                "Avatar"
            ]
        })

    def test_case_insensitive_search(self):
        result = search_movie(self.movies, "dArK")
        self.assertEqual(
            result["title"].tolist(),
            ["The Dark Knight"]
        )

    def test_partial_title_search(self):
        result = search_movie(self.movies, "man")
        self.assertEqual(
            result["title"].tolist(),
            ["Spider-Man", "Iron-Man"]
        )

    def test_punctuation_search(self):
        result = search_movie(self.movies, "Spider-Man")
        self.assertEqual(
            result["title"].tolist(),
            ["Spider-Man"]
        )

    def test_empty_search(self):
        result = search_movie(self.movies, "")
        self.assertTrue(result.empty)

    def test_whitespace_search(self):
        result = search_movie(self.movies, "   ")
        self.assertTrue(result.empty)

    def test_no_matching_title(self):
        result = search_movie(self.movies, "Titanic")
        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()

