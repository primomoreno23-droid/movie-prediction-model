"""
predict_test_movie.py
Movie Average Review Rating Prediction Model: look up a test-set movie by title and predict its rating.

Asks for a movie title, finds it in data/test.csv (movies released 2018 or later) and runs the trained
model on its already-preprocessed features, so nothing needs to be rebuilt. Because test movies have
a known IMDb rating, it shows the actual rating next to the prediction.

For movies that are not in the test set, use predict_movies.py instead.

Usage (from anywhere):
    python scripts/predict_test_movie.py
Type a title and press Enter; press Enter on an empty line to quit.
"""

import os

import joblib
import pandas as pd

# Constants
TARGET = "averageRating" # The column the model predicts.

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_FILE = os.path.join(PROJECT_FOLDER, "data", "test.csv")
MODEL_FILE = os.path.join(PROJECT_FOLDER, "results", "rating_model.joblib")

MAX_SUGGESTIONS = 10 # titles suggested when there is no exact match


def find_movies(test, title):
    """Test movies whose title matches exactly (ignoring capitals), or else contains the text."""

    titles = test["title"].str.lower().str.strip()
    wanted = title.lower().strip()

    exact = test[titles == wanted]

    if len(exact):
        return exact, True

    return test[titles.str.contains(wanted, regex=False, na=False)], False


def main(test_file, model_file):
    """Ask for titles and predict them until the user enters an empty line."""
    # Load the trained model and the preprocessed test movies once
    bundle = joblib.load(model_file)
    model, features = bundle["model"], bundle["features"]

    test = pd.read_csv(test_file)

    print(f"Loaded {len(test):,} test movies (released 2018 or later).")
    print("Type a movie title and press Enter (empty line to quit).\n")


    while True:
        title = input("Movie title: ").strip()

        if not title:
            break

        matches, exact = find_movies(test, title)

        # No exact match: suggest titles that contain the text
        if not exact:
            if len(matches) == 0:
                print("  Not in the test set. For other movies, use predict_movies.py.\n")
            else:
                print("  No exact match. Did you mean:")
                for _, movie in matches.head(MAX_SUGGESTIONS).iterrows():
                    print(f"    {movie['title']} ({movie['release_year']})")
                if len(matches) > MAX_SUGGESTIONS:
                    print(f"    ... and {len(matches) - MAX_SUGGESTIONS} more")
                print()
            continue

        # Exact match: predict every movie with that title (some titles are shared by several movies)
        predictions = model.predict(matches[features])

        for (_, movie), predicted in zip(matches.iterrows(), predictions):
            actual = movie[TARGET]
            print(f"  {movie['title']} ({movie['release_year']}): predicted {predicted:.2f}, "
                  f"actual {actual:.1f}, off by {abs(predicted - actual):.2f} stars")
        print()


if __name__ == "__main__":
    main(TEST_FILE, MODEL_FILE)
