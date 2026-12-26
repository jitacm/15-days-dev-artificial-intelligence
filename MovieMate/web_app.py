"""Lightweight, beginner-friendly local web interface for MovieMate.

Runs on Python's built-in http.server module and reuses recommender.py
directly so no extra web framework dependencies are required.

Usage:
    python3 web_app.py
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Ensure sibling recommender.py is importable regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommender import (  # noqa: E402
    DEFAULT_DATA_PATH,
    build_similarity_matrix,
    get_available_genres,
    get_first_movies,
    load_movies,
    recommend_movies,
    search_movie,
)

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MovieMate — Local Discovery App</title>
  <style>
    :root {
      --bg: #f8f9fa;
      --surface: #ffffff;
      --border: #e2e8f0;
      --ink: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --accent: #b91c1c;
      --accent-hover: #991b1b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 0 24px;
    }
    .header-inner {
      max-width: 1180px;
      margin: 0 auto;
      height: 64px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 24px;
    }
    .brand { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
    nav { display: flex; gap: 20px; }
    nav button {
      border: 0;
      background: none;
      padding: 6px 2px;
      font-size: 14px;
      font-weight: 500;
      color: var(--muted);
      border-bottom: 2px solid transparent;
      cursor: pointer;
    }
    nav button.active {
      color: var(--ink);
      font-weight: 600;
      border-bottom-color: var(--accent);
    }
    main { max-width: 1180px; margin: 0 auto; padding: 32px 24px 64px; }
    h1 { margin: 0 0 8px; font-size: 28px; letter-spacing: -0.02em; }
    .lead { margin: 0 0 24px; color: var(--muted); max-width: 680px; font-size: 15px; }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 24px;
    }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    input[type="text"], select {
      height: 40px;
      padding: 0 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #f8fafc;
      color: var(--ink);
      font-size: 14px;
    }
    input[type="text"] { flex: 1; min-width: 220px; }
    .btn {
      height: 40px;
      padding: 0 18px;
      border: 0;
      border-radius: 8px;
      background: var(--ink);
      color: #fff;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-accent { background: var(--accent); }
    .btn-accent:hover { background: var(--accent-hover); }
    .btn-ghost {
      background: #f1f5f9;
      color: var(--ink);
      height: 32px;
      padding: 0 12px;
      font-size: 12px;
    }
    .genres { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
    .genre-btn {
      border: 1px solid var(--border);
      background: #fff;
      color: var(--muted);
      padding: 5px 11px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
    }
    .genre-btn.active { background: var(--ink); border-color: var(--ink); color: #fff; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
      gap: 16px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
    }
    .meta { font-size: 12px; color: var(--subtle); font-variant-numeric: tabular-nums; }
    .title { margin: 4px 0; font-size: 17px; font-weight: 700; line-height: 1.3; }
    .genre-line { font-size: 12px; color: var(--muted); margin: 0 0 10px; }
    .overview { margin: 0; font-size: 13px; color: #334155; }
    .card-footer {
      border-top: 1px solid #f1f5f9;
      padding-top: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
    }
    .link-btn {
      border: 0;
      background: none;
      color: var(--accent);
      font-weight: 600;
      font-size: 12px;
      cursor: pointer;
      padding: 0;
    }
    .score-bar { height: 6px; background: #f1f5f9; border-radius: 999px; overflow: hidden; margin-top: 6px; }
    .score-fill { height: 100%; background: var(--accent); }
    .empty { text-align: center; padding: 48px 20px; color: var(--muted); }
    .hidden { display: none; }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">MovieMate</div>
      <nav>
        <button id="nav-catalogue" class="active" onclick="showTab('catalogue')">Catalogue</button>
        <button id="nav-recommender" onclick="showTab('recommender')">Recommender</button>
      </nav>
    </div>
  </header>

  <main>
    <section id="tab-catalogue">
      <h1>Movie Catalogue &amp; Discovery</h1>
      <p class="lead">Browse the 540-movie synthetic catalogue, filter by genre, or search titles using literal case-insensitive matching powered by <code>recommender.py</code>.</p>

      <div class="panel">
        <form class="controls" onsubmit="event.preventDefault(); runSearch();">
          <input id="search-input" type="text" placeholder='Try "Dr.", "A.I.", "C++", "(2021)", or blank...' />
          <select id="sort-select" onchange="loadCatalogue()">
            <option value="id">Sort: ID (1–540)</option>
            <option value="year_desc">Sort: Year (Newest)</option>
            <option value="year_asc">Sort: Year (Oldest)</option>
            <option value="title">Sort: Title (A–Z)</option>
          </select>
          <button type="submit" class="btn">Search</button>
          <button type="button" class="btn btn-ghost" onclick="resetCatalogue()">Reset</button>
        </form>
        <div id="genre-filters" class="genres"></div>
      </div>

      <p id="status-line" class="meta" style="margin-bottom: 14px;"></p>
      <div id="catalogue-grid" class="grid"></div>
    </section>

    <section id="tab-recommender" class="hidden">
      <h1>Similar Movie Recommendations</h1>
      <p class="lead">TF-IDF vectorization and cosine similarity computed directly from the catalogue. The selected movie is excluded from its own results.</p>

      <div class="panel">
        <form class="controls" onsubmit="event.preventDefault(); loadRecommendations();">
          <select id="movie-select" onchange="loadRecommendations()"></select>
          <select id="topn-select" onchange="loadRecommendations()">
            <option value="5">Top 5</option>
            <option value="8" selected>Top 8</option>
            <option value="12">Top 12</option>
          </select>
          <button type="submit" class="btn btn-accent">Find Similar</button>
        </form>
      </div>

      <div id="source-movie"></div>
      <div id="recs-grid" class="grid"></div>
    </section>
  </main>

  <script>
    let allGenres = [];
    let selectedGenre = "";
    let searchMode = false;

    function esc(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function showTab(tab) {
      document.getElementById("tab-catalogue").classList.toggle("hidden", tab !== "catalogue");
      document.getElementById("tab-recommender").classList.toggle("hidden", tab !== "recommender");
      document.getElementById("nav-catalogue").classList.toggle("active", tab === "catalogue");
      document.getElementById("nav-recommender").classList.toggle("active", tab === "recommender");
    }

    function renderCard(movie, showScore) {
      const genres = esc(movie.genres.split("|").join(" · "));
      const scoreHtml = showScore
        ? `<div class="meta">Similarity: <strong>${movie.similarity_score.toFixed(4)}</strong>
             <div class="score-bar"><div class="score-fill" style="width:${Math.max(4, Math.min(100, movie.similarity_score * 100))}%"></div></div>
           </div>`
        : "";
      return `
        <article class="card">
          <div>
            <div class="meta">ID ${movie.movie_id} · ${movie.year}</div>
            <h2 class="title">${esc(movie.title)}</h2>
            <p class="genre-line">${genres}</p>
            <p class="overview">${esc(movie.overview)}</p>
          </div>
          <div>
            ${scoreHtml}
            <div class="card-footer" style="${showScore ? "margin-top:10px" : ""}">
              <span class="meta">${esc(movie.director)}</span>
              <button class="link-btn" onclick="openRecs(${movie.movie_id})">Find similar →</button>
            </div>
          </div>
        </article>`;
    }

    async function init() {
      const res = await fetch("/api/meta");
      const meta = await res.json();
      allGenres = meta.genres;
      const genreBar = document.getElementById("genre-filters");
      genreBar.innerHTML =
        `<button class="genre-btn active" onclick="pickGenre('', this)">All genres</button>` +
        allGenres.map((g) => `<button class="genre-btn" onclick="pickGenre('${esc(g)}', this)">${esc(g)}</button>`).join("");

      const select = document.getElementById("movie-select");
      select.innerHTML = meta.titles
        .map((m) => `<option value="${m.movie_id}">#${m.movie_id} — ${esc(m.title)} (${m.year})</option>`)
        .join("");

      loadCatalogue();
      loadRecommendations();
    }

    function pickGenre(genre, btn) {
      selectedGenre = genre;
      searchMode = false;
      document.querySelectorAll(".genre-btn").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      loadCatalogue();
    }

    function runSearch() {
      searchMode = true;
      loadCatalogue();
    }

    function resetCatalogue() {
      document.getElementById("search-input").value = "";
      selectedGenre = "";
      searchMode = false;
      document.getElementById("sort-select").value = "id";
      document.querySelectorAll(".genre-btn").forEach((el, idx) => el.classList.toggle("active", idx === 0));
      loadCatalogue();
    }

    async function loadCatalogue() {
      const q = document.getElementById("search-input").value;
      const sort = document.getElementById("sort-select").value;
      const params = new URLSearchParams({
        q: q,
        genre: selectedGenre,
        sort: sort,
        search_mode: searchMode ? "1" : "0",
      });
      const res = await fetch("/api/movies?" + params.toString());
      const data = await res.json();
      const grid = document.getElementById("catalogue-grid");
      document.getElementById("status-line").textContent = data.label;

      if (!data.movies.length) {
        grid.innerHTML = `<div class="panel empty" style="grid-column:1/-1"><strong>No matching movies found.</strong><p>${esc(data.empty_reason || "Try a different title query or genre filter.")}</p></div>`;
        return;
      }
      grid.innerHTML = data.movies.map((m) => renderCard(m, false)).join("");
    }

    function openRecs(movieId) {
      document.getElementById("movie-select").value = String(movieId);
      showTab("recommender");
      loadRecommendations();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    async function loadRecommendations() {
      const movieId = document.getElementById("movie-select").value;
      const topN = document.getElementById("topn-select").value;
      const res = await fetch(`/api/recommend?movie_id=${encodeURIComponent(movieId)}&top_n=${encodeURIComponent(topN)}`);
      const data = await res.json();
      if (data.error) {
        document.getElementById("source-movie").innerHTML = `<div class="panel empty">${esc(data.error)}</div>`;
        document.getElementById("recs-grid").innerHTML = "";
        return;
      }
      document.getElementById("source-movie").innerHTML = `
        <div class="panel">
          <div class="meta">Selected · ID ${data.source.movie_id} · ${data.source.year} · ${esc(data.source.genres.split("|").join(" · "))}</div>
          <h2 class="title" style="font-size:22px">${esc(data.source.title)}</h2>
          <p class="overview">${esc(data.source.overview)}</p>
          <p class="meta" style="margin-top:8px">Director: ${esc(data.source.director)} · Cast: ${esc(data.source.cast.split(";").map(s => s.trim()).join(", "))}</p>
        </div>`;
      document.getElementById("recs-grid").innerHTML = data.recommendations.map((m) => renderCard(m, true)).join("");
    }

    init();
  </script>
</body>
</html>
"""


def _df_to_records(df: Any) -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    for row in records:
        row["movie_id"] = int(row["movie_id"])
        if "year" in row:
            row["year"] = int(row["year"])
        if "similarity_score" in row:
            row["similarity_score"] = float(row["similarity_score"])
    return records


def create_handler(movies: Any, similarity_matrix: Any) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to the loaded catalogue and similarity matrix."""

    class MovieMateHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)

            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/meta":
                titles = [
                    {"movie_id": int(r["movie_id"]), "title": str(r["title"]), "year": int(r["year"])}
                    for r in movies[["movie_id", "title", "year"]].to_dict(orient="records")
                ]
                self._send_json({"genres": get_available_genres(movies), "titles": titles})
                return

            if parsed.path == "/api/movies":
                query = params.get("q", [""])[0]
                genre = params.get("genre", [""])[0].strip()
                sort_key = params.get("sort", ["id"])[0]
                search_mode = params.get("search_mode", ["0"])[0] == "1"
                empty_reason = ""

                if search_mode:
                    result = search_movie(movies, query)
                    if not query.strip():
                        empty_reason = "Empty searches return zero results, matching search_movie(movies, query)."
                    if genre and not result.empty:
                        result = result[
                            result["genres"].apply(lambda g: genre in [p.strip() for p in str(g).split("|")])
                        ]
                    label = f"Search results for {query!r}: {len(result)} movie(s)"
                elif genre:
                    result = movies[
                        movies["genres"].apply(lambda g: genre in [p.strip() for p in str(g).split("|")])
                    ].copy()
                    label = f"Genre {genre}: {len(result)} movie(s)"
                else:
                    result = get_first_movies(movies, 20)
                    label = f"Showing first {len(result)} of {len(movies)} movies"

                if not result.empty:
                    if sort_key == "year_desc" and "year" in result.columns:
                        result = result.sort_values(by=["year", "movie_id"], ascending=[False, True])
                    elif sort_key == "year_asc" and "year" in result.columns:
                        result = result.sort_values(by=["year", "movie_id"], ascending=[True, True])
                    elif sort_key == "title":
                        result = result.sort_values(by=["title"], key=lambda s: s.str.lower())
                    else:
                        result = result.sort_values(by=["movie_id"], ascending=True)

                self._send_json({
                    "label": label,
                    "empty_reason": empty_reason,
                    "movies": _df_to_records(result),
                })
                return

            if parsed.path == "/api/recommend":
                try:
                    movie_id = int(params.get("movie_id", ["1"])[0])
                    top_n = int(params.get("top_n", ["8"])[0])
                    source_df = movies.loc[movies["movie_id"] == movie_id]
                    if source_df.empty:
                        raise ValueError(f"Movie ID {movie_id} was not found in the catalogue.")
                    recs_df = recommend_movies(
                        movies,
                        movie_id=movie_id,
                        top_n=top_n,
                        similarity_matrix=similarity_matrix,
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return

                self._send_json({
                    "source": _df_to_records(source_df)[0],
                    "recommendations": _df_to_records(recs_df),
                })
                return

            self.send_error(404, "Not found")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep terminal output quiet and readable for beginners.
            return

    return MovieMateHandler


def main() -> None:
    """Load the dataset, build the TF-IDF similarity matrix, and start the local server."""
    movies = load_movies(DEFAULT_DATA_PATH)
    similarity_matrix = build_similarity_matrix(movies)
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), create_handler(movies, similarity_matrix))
    print(f"MovieMate visual app running at http://localhost:{port} (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MovieMate server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
