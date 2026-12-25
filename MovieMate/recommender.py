"""Core data loading, search, and content-based recommendation logic for MovieMate."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "movies.csv"
REQUIRED_COLUMNS = ("movie_id", "title", "genres")


def load_movies(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the movie catalogue CSV file.

    Args:
        csv_path: Path to the movies CSV file.

    Returns:
        A pandas DataFrame containing the movie catalogue.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Movie dataset not found at: {path}")

    movies = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in movies.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    # Ensure movie_id is numeric and text columns contain strings without NaN values.
    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="raise").astype(int)
    for col in ("title", "genres", "director", "cast", "overview"):
        if col in movies.columns:
            movies[col] = movies[col].fillna("").astype(str)

    return movies


def get_first_movies(movies: pd.DataFrame, count: int = 20) -> pd.DataFrame:
    """Return the first `count` movies from the catalogue."""
    if count <= 0:
        return movies.iloc[0:0].copy()
    return movies.head(count).copy()


def get_available_genres(movies: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique movie genres in the catalogue."""
    if "genres" not in movies.columns or movies.empty:
        return []

    unique_genres: set[str] = set()
    for entry in movies["genres"].fillna("").astype(str):
        for genre in entry.split("|"):
            cleaned = genre.strip()
            if cleaned:
                unique_genres.add(cleaned)

    return sorted(unique_genres)


def search_movie(movies: pd.DataFrame, query: str) -> pd.DataFrame:
    """Search movies by title using case-insensitive literal substring matching.

    Rules:
    - Leading and trailing spaces are removed from the query.
    - An empty or whitespace-only query returns an empty DataFrame.
    - Matching is case-insensitive and supports partial titles.
    - Punctuation is treated as literal text (never as regex patterns).

    Args:
        movies: DataFrame containing at least a ``title`` column.
        query: Title search text entered by the user.

    Returns:
        A DataFrame containing all matching rows (preserving original columns).
    """
    if "title" not in movies.columns:
        raise ValueError("Movies DataFrame must contain a 'title' column.")

    if not isinstance(query, str):
        return movies.iloc[0:0].copy()

    cleaned_query = query.strip()
    if not cleaned_query:
        return movies.iloc[0:0].copy()

    titles = movies["title"].fillna("").astype(str)
    mask = titles.str.contains(cleaned_query, case=False, regex=False, na=False)
    return movies.loc[mask].copy()


def _build_content_corpus(movies: pd.DataFrame) -> pd.Series:
    """Combine relevant movie metadata columns into one text field per movie."""
    parts: list[pd.Series] = []
    if "genres" in movies.columns:
        # Replace pipe separators with spaces so TF-IDF tokenizes each genre cleanly.
        parts.append(movies["genres"].fillna("").astype(str).str.replace("|", " ", regex=False))

    for col in ("title", "director", "cast", "overview"):
        if col in movies.columns:
            parts.append(movies[col].fillna("").astype(str))

    if not parts:
        raise ValueError("Movies DataFrame has no text columns to vectorize.")

    combined = parts[0]
    for series in parts[1:]:
        combined = combined + " " + series
    return combined.str.strip()


def build_similarity_matrix(movies: pd.DataFrame) -> np.ndarray:
    """Convert movie text features with TF-IDF and compute cosine similarity matrix.

    Args:
        movies: DataFrame of movies.

    Returns:
        A 2D numpy array of shape (n_movies, n_movies) with cosine similarity scores.
    """
    if movies.empty:
        return np.empty((0, 0), dtype=float)

    corpus = _build_content_corpus(movies)
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return cosine_similarity(tfidf_matrix, tfidf_matrix)


def recommend_movies(
    movies: pd.DataFrame,
    movie_id: int,
    top_n: int = 5,
    similarity_matrix: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Recommend movies most similar to the movie identified by ``movie_id``.

    Args:
        movies: DataFrame containing at least ``movie_id``, ``title``, and ``genres``.
        movie_id: The ID of the movie to base recommendations on.
        top_n: Maximum number of similar movies to return.
        similarity_matrix: Optional precomputed cosine similarity matrix aligned
            with ``movies`` row order.

    Returns:
        A DataFrame of recommended movies sorted by descending ``similarity_score``.
        The selected movie itself is never included in the results.

    Raises:
        ValueError: If ``movie_id`` is not found or ``top_n`` is not positive.
    """
    if "movie_id" not in movies.columns:
        raise ValueError("Movies DataFrame must contain a 'movie_id' column.")
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    # Reset index internally so row positions align strictly with the matrix.
    indexed_movies = movies.reset_index(drop=True)
    matches = indexed_movies.index[indexed_movies["movie_id"] == movie_id].tolist()
    if not matches:
        raise ValueError(f"Movie ID {movie_id} was not found in the catalogue.")

    target_idx = matches[0]
    matrix = (
        similarity_matrix
        if similarity_matrix is not None
        else build_similarity_matrix(indexed_movies)
    )

    if matrix.shape != (len(indexed_movies), len(indexed_movies)):
        raise ValueError("similarity_matrix shape does not match the number of movies.")

    scores = list(enumerate(matrix[target_idx]))
    # Exclude the selected movie itself before sorting.
    other_scores = [(idx, float(score)) for idx, score in scores if idx != target_idx]
    other_scores.sort(key=lambda item: (-item[1], int(indexed_movies.at[item[0], "movie_id"])))

    top_items = other_scores[:top_n]
    if not top_items:
        empty = indexed_movies.iloc[0:0].copy()
        empty["similarity_score"] = pd.Series(dtype=float)
        return empty

    indices = [idx for idx, _ in top_items]
    result = indexed_movies.iloc[indices].copy()
    result["similarity_score"] = [round(score, 4) for _, score in top_items]
    return result.reset_index(drop=True)
