"""MovieMate console interface."""
from data_loader import load_movies
from recommender import (
    available_genres, create_feature_matrix, recommend_movies, search_movie,shared_terms
)

LINE = "=" * 76


def heading(title):
    print(f"\n{LINE}\n{title.center(len(LINE))}\n{LINE}")


def display_menu():
    heading("MOVIEMATE  /  Movie Recommendation System")
    print("1. Display Movies\n2. Search Movie\n3. Get Movie Recommendations")
    print("4. Display Available Genres\n5. Exit Application")


def display_movies(movies):
    """Print the supplied rows, keeping blank ratings readable."""
    print(f"{'ID':<5} {'Title':<26} {'Year':<5} {'Genres':<30} Rating")
    print("-" * len(LINE))
    for movie in movies.itertuples():
        genres = ", ".join(g.strip().title() for g in movie.genres.split("|"))
        print(f"{movie.movie_id:<5} {movie.title.strip():<26} "
              f"{movie.release_year or '-':<5} {genres:<30} "
              f"{movie.rating.strip() or '-':>6}")


def display_genres(movies):
    genres = available_genres(movies)
    heading(f"AVAILABLE GENRES ({len(genres)})")
    for start in range(0, len(genres), 3):
        print("".join(f"{name:<24}" for name in genres[start:start + 3]))


def select_movie(movies):
    """Only accept an ID from the current set of results."""
    while True:
        choice = input("Movie ID for recommendations (Enter to return): ").strip()
        if not choice:
            return None
        if choice in movies["movie_id"].values:
            return choice
        print("Please enter an ID from the matching movies.")


def main():
    try:
        movies = load_movies()
    except (OSError, ValueError) as error:
        print(f"Cannot load movies.csv: {error}")
        return

    print(f"Available movies: {len(movies)}")
    matrix = None
    while True:
        display_menu()
        choice = input("Enter your choice: ").strip()
        if choice == "5":
            break
        if choice == "1":
            heading("FIRST 20 MOVIES")
            display_movies(movies.head(20))
        elif choice == "4":
            display_genres(movies)
        elif choice in ("2", "3"):
            matches = movies
            if choice == "2":
                query = input("Enter all or part of a title: ")
                matches = search_movie(movies, query)
                if matches.empty:
                    print("No movies found. Try another title.")
                    continue
                display_movies(matches)
            movie_id = select_movie(matches)
            if movie_id is None:
                continue
            # Build the matrix only on the first valid request in this session.
            if matrix is None:
                matrix = create_feature_matrix(movies)
            picks = recommend_movies(movies, movie_id, matrix)
            heading("MOVIE RECOMMENDATIONS")
            selected = matches.loc[matches["movie_id"] == movie_id, "title"]
            print("Selected movie:", selected.iloc[0].strip())
            if picks.empty:
                print("No similar movies found.")
            reasons = shared_terms(movies, movie_id, picks["movie_id"])
            for rank, (title, words) in enumerate(zip(picks["title"], reasons), 1):
                print(f"{rank}. {title.strip()}")
                print(f"   Shared words: {', '.join(words)}")
        else:
            print("Invalid choice. Enter a number from 1 to 5.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    print("Thanks for using MovieMate. Goodbye!")
