# MovieMate

MovieMate is a beginner-friendly, content-based movie recommendation project built in Python for the **JIT ACM 15 Days Dev Challenge** (`jitacm/15-days-dev-artificial-intelligence`).

It uses a synthetic catalogue of **540 fictional movies** (`data/movies.csv`) and recommends similar titles using **TF-IDF vectorization** and **cosine similarity** — with no paid APIs or external services required.

## Features

- Display the first 20 movies from the catalogue.
- Search movies by title with case-insensitive, partial matching.
- Treat punctuation (such as `Dr.`, `A.I.`, `C++`, `(2021)`, `2:15`, and `?`) as literal text instead of regex patterns.
- Strip leading and trailing spaces from search queries.
- Return no results for empty or whitespace-only searches.
- Recommend similar movies for any valid `movie_id` while excluding the selected movie itself.
- List all unique movie genres in alphabetical order.
- Simple menu-driven console interface (`main.py`) with clear error handling and a quit option.
- Lightweight local visual web interface (`web_app.py`) with movie cards, genre filtering, literal search, and recommendations using Python's built-in `http.server` (no extra framework dependencies needed).
- Automated unit tests built with Python's standard `unittest` module.

## Technologies Used

- **Python 3.10+**
- **Pandas** — CSV loading, filtering, and DataFrame manipulation
- **Scikit-learn** — `TfidfVectorizer` and `cosine_similarity`
- **NumPy** — similarity matrix storage and indexing
- **Unittest** — built-in automated testing framework

## Project Folder Structure

```text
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
```

## Installation Instructions

1. **Clone the repository** (or navigate to the `MovieMate/` folder inside your fork of `jitacm/15-days-dev-artificial-intelligence`):

   ```bash
   git clone https://github.com/jitacm/15-days-dev-artificial-intelligence.git
   cd 15-days-dev-artificial-intelligence/MovieMate
   ```

2. **Create and activate a virtual environment** (recommended):

   ```bash
   python3 -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## How to Run the Application

### Option A: Visual Web Interface (Recommended)

Start the local browser app (uses Python's built-in `http.server`, no extra packages required):

```bash
python3 web_app.py
```

Open `http://localhost:8000` in your browser to browse movie cards, filter by genre, search titles, and discover similar movies.

### Option B: Console Interface

Run the menu-driven console interface from inside the `MovieMate/` directory:

```bash
python3 main.py
```

### Menu Options

```text
=== MovieMate Console ===
1. Show first 20 movies
2. Search movies by title
3. Recommend similar movies by movie ID
4. Display available genres
5. Quit
```

## How to Run Automated Tests

Run the `unittest` suite from inside the `MovieMate/` directory:

```bash
python3 -m unittest discover -s tests -v
```

All tests in `tests/test_recommender.py` use small, self-contained sample DataFrames so they do not depend on `data/movies.csv`.

## Example Usage

Using `recommender.py` directly in Python:

```python
from recommender import (
    load_movies,
    search_movie,
    get_available_genres,
    recommend_movies,
)

movies = load_movies()

# Literal, case-insensitive partial search
matches = search_movie(movies, "  Dr.  ")
print(matches[["movie_id", "title", "genres"]])

# Empty search returns an empty DataFrame
empty = search_movie(movies, "   ")
print(empty.empty)  # True

# List genres
print(get_available_genres(movies))

# Recommend 5 movies similar to movie_id 1
recs = recommend_movies(movies, movie_id=1, top_n=5)
print(recs[["movie_id", "title", "genres", "similarity_score"]])
```

## How TF-IDF and Cosine Similarity Work

1. **Combining Movie Text Features**: For each movie, MovieMate combines its genres, title, director, cast, and overview into a single text description.
2. **TF-IDF (Term Frequency – Inverse Document Frequency)**: `TfidfVectorizer` converts each movie description into a numerical vector. Words that appear often in one movie but rarely across the rest of the catalogue (like `chronologist`, `lighthouse`, or `smuggling`) receive higher weights than common filler words.
3. **Cosine Similarity**: `cosine_similarity` measures the angle between two movie vectors. A score close to `1.0` means the two movies share very similar weighted keywords and genres, while a score close to `0.0` means they share little overlap.
4. **Ranking & Self-Exclusion**: MovieMate sorts all other movies by descending similarity score, removes the selected movie itself, and returns the top `N` matches.

## GitHub Contribution Notes (`jitacm/15-days-dev-artificial-intelligence`)

When contributing this folder to `jitacm/15-days-dev-artificial-intelligence`:

- Only add or update files inside `MovieMate/` — do not modify unrelated project folders.
- Do not commit `.venv/`, `__pycache__/`, `.pyc` files, or secrets.
- Keep existing repository guidelines and useful files intact.

**Files added / updated inside `MovieMate/`:**

- `MovieMate/data/movies.csv` — 540 fictional movies with genres, years, directors, cast, and overviews
- `MovieMate/recommender.py` — data loader, `search_movie`, TF-IDF vectorization, cosine similarity, and genre helper
- `MovieMate/main.py` — menu-driven console interface
- `MovieMate/web_app.py` — lightweight local visual web app (movie cards, genre filtering, search, recommendations)
- `MovieMate/tests/test_recommender.py` — `unittest` suite using isolated sample DataFrames
- `MovieMate/requirements.txt` — Python package dependencies (`pandas`, `scikit-learn`, `numpy`)
- `MovieMate/README.md` — project documentation

## Future Improvement Ideas

- Add filtering by release year range or multiple genres simultaneously.
- Save a user's favorite movies and compute blended group recommendations.
- Support optional synopsis keyword highlighting in console search output.
- Export recommendation lists to JSON or CSV.
- Add fuzzy typo-tolerant matching as an optional mode alongside literal title search.
