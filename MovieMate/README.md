MovieMate 🎬

MovieMate is a simple Python-based movie recommendation project created for the JIT ACM 15 Days Dev Challenge.

It helps users search for movies and discover similar movies based on their genres, story, cast, and other details.

Features

- View the first 20 movies.
- Search movies by title.
- Search without worrying about uppercase or lowercase letters.
- Find similar movies using a movie ID.
- View all available movie genres.
- Use a simple console-based menu.
- Browse movies through a basic web interface.
- Run automated tests to check the search functionality.

Technologies Used

- Python
- Pandas
- Scikit-learn
- NumPy
- HTML and CSS
- Python Unittest

Project Structure

MovieMate/
├── data/
│   └── movies.csv
├── tests/
│   └── test_recommender.py
├── recommender.py
├── main.py
├── web_app.py
├── requirements.txt
└── README.md

How to Run

1. Install the required libraries:

pip install -r requirements.txt

2. Run the console application:

python main.py

3. Run the web application:

python web_app.py

Then open "http://localhost:8000" in your browser.

How to Run Tests

python -m unittest discover -s tests -v

How Does It Recommend Movies?

MovieMate uses two techniques:

- TF-IDF: Converts movie information into numerical data.
- Cosine Similarity: Compares movies and finds titles with similar information.

This helps MovieMate suggest movies that are similar to the one selected.

Future Improvements

- Add movie ratings.
- Add a favourite movies option.
- Improve movie search.
- Add more movie filters.

---

Made for the JIT ACM 15 Days Dev Challenge.
