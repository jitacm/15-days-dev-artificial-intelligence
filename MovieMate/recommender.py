"""Title lookup and content-based recommendations."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def search_movie(movies, query):
    """Search for literal text, including punctuation."""
    query = query.strip()
    if not query:
        return movies.iloc[:0]
    matches = movies["title"].str.contains(query, case=False, regex=False)
    return movies[matches]


def available_genres(movies):
    """Collect display labels without rewriting the raw genre column."""
    labels = set()
    for group in movies["genres"]:
        for genre in group.split("|"):
            if genre.strip():
                labels.add(genre.strip().title())
    return sorted(labels)


def preprocess_text(text):
    """Turn pipes and punctuation into word boundaries."""
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def create_feature_matrix(movies):
    """Build one row of word weights per movie."""
    content = movies["genres"] + " " + movies["description"]
    # TF-IDF gives less weight to words found in many different films.
    vectorizer = TfidfVectorizer(stop_words="english")
    return vectorizer.fit_transform(content.map(preprocess_text))


def calculate_similarity(matrix, position):
    """Compare just the selected row with every row in the catalogue."""
    return cosine_similarity(matrix[position], matrix)[0]


def recommend_movies(movies, movie_id, matrix=None):
    """Return up to five distinct titles with a positive similarity."""
    ids = movies["movie_id"].tolist()
    position = ids.index(str(movie_id))
    if matrix is None:
        matrix = create_feature_matrix(movies)
    scores = calculate_similarity(matrix, position)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    seen = {movies.iloc[position]["title"].strip().casefold()}
    picks = []
    for index in ranked:
        if scores[index] <= 0:
            break
        title = movies.iloc[index]["title"].strip().casefold()
        if title in seen:
            continue
        seen.add(title)
        picks.append(index)
        if len(picks) == 5:
            break
    return movies.iloc[picks]


def shared_terms(movies, movie_id, pick_ids, limit=5):
    """For each pick, list the words that add most to its similarity score."""
    content = (movies["genres"] + " " + movies["description"]).map(preprocess_text)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(content)
    words = vectorizer.get_feature_names_out()
    ids = movies["movie_id"].tolist()
    selected = matrix[ids.index(movie_id)]
    explanations = []
    for pick_id in pick_ids:
        weights = selected.multiply(matrix[ids.index(pick_id)]).toarray()[0]
        ranked = sorted(weights.nonzero()[0], key=lambda i: weights[i], reverse=True)
        explanations.append([str(words[i]) for i in ranked[:limit]])
    return explanations