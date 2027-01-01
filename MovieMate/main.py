"""Interactive menu-driven console interface for MovieMate."""

from __future__ import annotations

import pandas as pd

from recommender import (
    DEFAULT_DATA_PATH,
    build_similarity_matrix,
    get_available_genres,
    get_first_movies,
    load_movies,
    recommend_movies,
    search_movie,
)


def print_movies_table(movies: pd.DataFrame, show_score: bool = False) -> None:
    """Print movies in a clean, readable console table."""
    if movies.empty:
        print("  (No movies to display.)")
        return

    header = f"{'ID':>4}  {'Title':<32}  {'Year':>4}  {'Genres':<24}"
    if show_score and "similarity_score" in movies.columns:
        header += f"  {'Score':>6}"
    print(header)
    print("-" * len(header))

    for _, row in movies.iterrows():
        movie_id = int(row["movie_id"])
        title = str(row["title"])
        if len(title) > 30:
            title = title[:29] + "…"
        year = str(row["year"]) if "year" in movies.columns else "-"
        genres = str(row["genres"]).replace("|", ", ")
        if len(genres) > 22:
            genres = genres[:21] + "…"

        line = f"{movie_id:>4}  {title:<32}  {year:>4}  {genres:<24}"
        if show_score and "similarity_score" in movies.columns:
            line += f"  {float(row['similarity_score']):>6.4f}"
        print(line)


def show_menu() -> None:
    """Display the main MovieMate console menu."""
    print("\n=== MovieMate Console ===")
    print("1. Show first 20 movies")
    print("2. Search movies by title")
    print("3. Recommend similar movies by movie ID")
    print("4. Display available genres")
    print("5. Quit")


def main() -> None:
    """Run the interactive MovieMate console loop."""
    try:
        movies = load_movies(DEFAULT_DATA_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading movie catalogue: {exc}")
        return

    print(f"Loaded {len(movies)} movies from {DEFAULT_DATA_PATH.name}.")
    similarity_matrix = build_similarity_matrix(movies)

    while True:
        show_menu()
        choice = input("Choose an option (1-5): ").strip()

        if choice == "1":
            print("\nFirst 20 Movies:")
            print_movies_table(get_first_movies(movies, count=20))

        elif choice == "2":
            query = input("Enter a movie title (or part of a title): ")
            results = search_movie(movies, query)
            if results.empty:
                print("\nNo matching movies found.")
            else:
                print(f"\nFound {len(results)} matching movie(s):")
                print_movies_table(results)

        elif choice == "3":
            raw_id = input("Enter the movie ID: ").strip()
            try:
                movie_id = int(raw_id)
            except ValueError:
                print("\nInvalid input. Please enter a whole number for the movie ID.")
                continue

            raw_count = input("How many recommendations? (default 5): ").strip()
            top_n = 5
            if raw_count:
                try:
                    top_n = int(raw_count)
                except ValueError:
                    print("\nInvalid count. Using default of 5 recommendations.")
                    top_n = 5

            try:
                selected = movies.loc[movies["movie_id"] == movie_id].iloc[0]
                recommendations = recommend_movies(
                    movies,
                    movie_id=movie_id,
                    top_n=top_n,
                    similarity_matrix=similarity_matrix,
                )
            except (IndexError, ValueError) as exc:
                print(f"\nCould not generate recommendations: {exc}")
                continue

            print(f"\nSelected Movie: [{movie_id}] {selected['title']} ({selected['genres'].replace('|', ', ')})")
            print(f"Top {len(recommendations)} Similar Movies:")
            print_movies_table(recommendations, show_score=True)

        elif choice == "4":
            genres = get_available_genres(movies)
            print(f"\nAvailable Genres ({len(genres)}):")
            for index, genre in enumerate(genres, start=1):
                print(f"  {index:>2}. {genre}")

        elif choice == "5":
            print("\nGoodbye! Thanks for using MovieMate.")
            break

        else:
            print("\nInvalid choice. Please enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
