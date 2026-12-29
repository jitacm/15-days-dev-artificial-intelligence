import unittest
from chatbot import (
    preprocess_text,
    tokenize_input,
    match_keywords,
    get_response,
    FALLBACK
)


class TestCampusBot(unittest.TestCase):

    def setUp(self):
        self.entries = [
            {
                "id": 1,
                "category": "Library",
                "question": "What are the library hours?",
                "keywords": ["library", "hours", "timing"],
                "response": "Library opens at 9 AM."
            },
            {
                "id": 2,
                "category": "Greeting",
                "question": "Hi",
                "keywords": ["hi", "hello", "greetings"],
                "response": "Hello! How can I help you?"
            }
        ]

    def test_punctuation_handling(self):
        self.assertEqual(preprocess_text("Library hours?"), "library hours")

    def test_uppercase_and_lowercase(self):
        self.assertEqual(
            preprocess_text("LIBRARY HOURS"),
            preprocess_text("library hours")
        )

    def test_whole_word_matching(self):
        self.assertEqual(tokenize_input("highlight"), ["highlight"])
        self.assertEqual(match_keywords(["highlight"], ["hi"]), 0)

    def test_repeated_words_count_once(self):
        self.assertEqual(match_keywords(["library", "library"], ["library"]), 1)

    def test_correct_answer(self):
        self.assertEqual(
            get_response("Library hours?", self.entries),
            "Library opens at 9 AM."
        )

    def test_greeting(self):
        self.assertEqual(
            get_response("Hi", self.entries),
            "Hello! How can I help you?"
        )

    def test_empty_question(self):
        self.assertIn(
            "Please enter a question",
            get_response("!!!", self.entries)
        )

    def test_unknown_question(self):
        self.assertEqual(
            get_response("Will it rain tomorrow?", self.entries),
            FALLBACK
        )


if __name__ == "__main__":
    unittest.main()
