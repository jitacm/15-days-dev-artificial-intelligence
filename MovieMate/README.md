MovieMate 🎬

MovieMate is a beginner-friendly Python project that helps users search for movies and discover similar movies using TF-IDF and Cosine Similarity.

It uses a collection of 540 fictional movies.

Features

- Browse movies.
- Search movies by title.
- Find similar movies.
- Explore available genres.
- Use a console interface or a simple web interface.
- Automated unit tests.

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- HTML and CSS
- Unittest

How to Run the Project

1. Clone the repository

git clone https://github.com/jitacm/15-days-dev-artificial-intelligence.git

2. Open the MovieMate folder

cd 15-days-dev-artificial-intelligence/MovieMate

3. Install dependencies

pip install -r requirements.txt

4. Run MovieMate

Console application:

python main.py

Web application:

python web_app.py

Open "http://localhost:8000" in your browser to use the web interface.

Run Automated Tests

python -m unittest discover -s tests -v

How It Works

MovieMate uses:

- TF-IDF to convert movie information into numerical data.
- Cosine Similarity to compare movies and recommend similar titles.

Future Improvements

- Add movie ratings.
- Add a favourites feature.
- Improve movie search.
- Add more filtering options.

---

Created for the JIT ACM 15 Days Dev Challenge.
