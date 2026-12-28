# MovieMate – Movie Recommendation System

**JIT ACM 15 Days Dev Challenge 2026 · Artificial Intelligence**

## Project Overview

MovieMate is a Python console application for exploring a fictional movie catalogue. Pick a film and see which other stories share its themes. The application runs offline once its dependencies are installed.

## Problem Statement

A viewer who enjoyed a story about a clockmaker and a stranger ageing backwards might want another time-travel story. A list of popular films gives little guidance. How can a program use a short description and genre labels to find similar stories?

## Project Objectives

- Make movies easy to find even when the viewer remembers only part of a title.
- Turn descriptions and genres into comparable numerical features.
- Give contributors a small, reproducible example of recommendation ranking.

## Existing Features

| Choice | Action |
| --- | --- |
| 1 | Browse the first 20 records with IDs, years, genres and ratings. |
| 2 | Find literal title fragments regardless of case and choose a matching ID. |
| 3 | Enter a known ID to request up to five similar movies. |
| 4 | See the unique genres and their count. |
| 5 | Close the application. |

## Technology Stack

Python 3.10+, pandas for CSV tables and scikit-learn for TF-IDF and cosine similarity.

## Artificial Intelligence Concepts Covered

| Concept | What it means in MovieMate |
| --- | --- |
| Content-based filtering | Compare a film's own attributes with those of other films. |
| Natural language processing (NLP) | Use a computer to identify useful patterns in written descriptions. |
| Text preprocessing | Lowercase words and replace punctuation and genre separators with spaces. |
| TF-IDF vectorization | Give each movie a row of word weights. A word that appears often in one film but rarely across the catalogue can receive a high weight. |
| Cosine similarity | Compare the directions of two rows of weights. For these nonnegative features, zero means no shared weighted words and one means identical direction. |
| Recommendation ranking | Place the strongest matches first and keep up to five distinct titles. |

## Dataset Description

The CSV contains **540 fictional movies**, each with two genres and an English synopsis. The 15 genres span Action through Thriller. The nine film languages are English, Hindi, Japanese, Kannada, Korean, Malayalam, Marathi, Tamil and Telugu.

Some records have missing directors, shorter cast lists, blank ratings or vote counts, extra spaces, mixed genre capitalization or duration units. A dash marks a missing rating on screen. The original CSV stays unchanged.

## Dataset Source and Licensing

The catalogue is original synthetic data created for MovieMate. Titles, credits, descriptions, release details and audience figures are fictional. Any resemblance to real films or people is coincidental. No third-party movie database was used.

The synthetic dataset in `data/movies.csv` is offered under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). This dedication covers the dataset only.

## Dataset Column Explanation

| Column | Purpose |
| --- | --- |
| `movie_id` | Unique identifier used for selection, read as text. |
| `title` | Display name searched by the viewer. |
| `release_year` | Fictional year of release. |
| `genres` | Genre labels separated by a vertical bar. |
| `director` | Director name, sometimes blank. |
| `cast` | Actor names separated by vertical bars. |
| `language` | Primary spoken language. |
| `duration` | Running time in minutes. |
| `rating` | Fictional audience rating out of 10, when available. |
| `vote_count` | Number of simulated votes, when available. |
| `description` | Short English plot summary used for matching. |
| `country` | Fictional production country. |

## How the Recommendation System Works

1. Combine each film's genres and synopsis. Clean punctuation and case in memory.
2. On the first valid selection, build a TF-IDF matrix using scikit-learn's English stop words. Reuse the matrix during the session.
3. Compare the selected row with every row using cosine similarity.
4. Sort by decreasing score. Ties keep CSV order. Skip the selected title, repeated titles and zero scores.
5. Display up to five matches. If none qualify, show a message.

## Project Structure

```text
MovieMate/
├── main.py            # Console and navigation
├── recommender.py     # Search, genres and similarity
├── data_loader.py     # CSV loading and validation
├── data/
│   └── movies.csv
├── requirements.txt
└── README.md
```

## Installation Instructions

You need Python 3.10 or above and pip. Open a terminal in the MovieMate directory and install both dependencies.

```bash
pip install -r requirements.txt
```

## How to Run the Application

```bash
python main.py
```

On Linux or macOS, use the following command if your interpreter is named `python3`.

```bash
python3 main.py
```

## Application Workflow

Choose **2**, type `paper cl` and select ID **1**. To return without selecting a movie, press Enter at the ID prompt. Use **3** to try another known ID, such as **18**, or **5** to quit.

## Sample Console Output

The following excerpt shows the result for ID 1 with the supplied CSV.

```text
Selected movie: Paper Clock
1. Wild Passage
2. Forgotten Passage
3. Distant Garden
4. Paper Passage
5. Forgotten Door
```

## Current Limitations

Films with similar wording can outrank films with related ideas expressed through synonyms. Repeated plot patterns in the synthetic data can make results look very similar. Everyone selecting the same film gets the same ranking. Ratings, viewing history and language preferences have no influence. The sample catalogue cannot establish how well the approach works for real viewers.

## Future Enhancements

Explore richer search filters, a local watchlist, explanations of shared keywords and a more diverse mix of suggestions. Evaluate proposed ranking changes against examples reviewed by people.

## Contribution Opportunities

| Level | Suggested issue | How to check the change |
| --- | --- | --- |
| Beginner | Add tests for title searches in `recommender.py`. | Cover mixed case, punctuation and empty input. |
| Beginner | Report missing metadata in `data_loader.py`. | Compare counts against a small CSV with known blanks. |
| Intermediate | Add a language filter to the search flow. | Confirm every displayed ID belongs to the selected language. |
| Intermediate | Explain a recommendation using shared terms. | Check that highlighted words occur in both records. |
| Advanced | Evaluate precision at five using human relevance labels. | Publish the labelled examples and a repeatable baseline. |
| Advanced | Compare ranking diversity across genres. | Measure genre coverage and relevance on the same selections. |
## Quick Testing Checklist

Before submitting a pull request for MovieMate, verify these basics:

- **Case-insensitive title search:** Choose option `2` and test mixed-case queries (such as `paper cl`), punctuation, and empty input to confirm matches behave as expected.
- **Known ID recommendation:** Choose option `3` with a known ID (such as `1` for *Paper Clock* or `10`) and confirm up to five distinct recommendations are shown without repeating the selected title.
- **Blank metadata handling:** Check that rows with missing ratings, directors, or durations still load cleanly and display a dash (`-`) for missing ratings.
- **Genre listing:** Choose option `4` and confirm unique genres and their counts display properly.
- **Original CSV preserved:** Ensure `data/movies.csv` remains unchanged when making code or documentation updates.

## Contribution Guidelines

1. Check existing issues and describe one change with an example of the expected behaviour.
2. Work on a focused branch. Keep console input separate from data and ranking logic.
3. Test a normal case and an edge case. Confirm the original menu still works.
4. Open a pull request linking the issue. Include the commands you ran and a short before-and-after example. Document the source and redistribution terms of any new data.
