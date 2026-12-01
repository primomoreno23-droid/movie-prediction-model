"""
train_model.py
Movie Average Review Rating Prediction Model: training and evaluation.

Uses the files written by preprocess_movies.py:
    data/train.csv
    data/test.csv
    data/feature_columns.txt

Steps (each one is a section of main() below, in this order):
    1. Load the data and the list of feature columns.
    2. Hold out the last years of train (2014-2017) as a VALIDATION set.
    3. Try each combination of model settings; keep the one with the lowest
       validation error.
    4. Retrain the chosen settings on ALL of train.
    5. Evaluate ONCE on test (2018+) and compare with a simple baseline.
    6. Measure which features the model relies on most.
    7. Save the model and the reports to results/.

Usage (from anywhere):
    python scripts/train_model.py
"""

import itertools
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Constants
TARGET = "averageRating" # The column the model predicts.

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FOLDER = os.path.join(PROJECT_FOLDER, "data")
RESULTS_FOLDER = os.path.join(PROJECT_FOLDER, "results")

VALIDATION_FROM_YEAR = 2014 # Training movies from this year onward


# Model Settings

PARAMETER_GRID = {
    # How big a step each new tree's correction takes.
    "learning_rate": [0.05, 0.1],
    # The most end points each tree can have.
    "max_leaf_nodes": [31, 63],
    # The fewest training movies allowed in a leaf.
    "min_samples_leaf": [20, 100],
}

MAX_TREES = 2000                # upper limit; early stopping picks the real number
EARLY_STOPPING_FRACTION = 0.1   # share of the training data held back to decide when to stop
EARLY_STOPPING_PATIENCE = 30    # stop after this many trees without improvement

USE_VOTE_WEIGHTS = True


IMPORTANCE_SAMPLE_SIZE = 5000   # test movies used to measure importance
IMPORTANCE_REPEATS = 3          # times each feature is scrambled
TOP_FEATURES_TO_PRINT = 15
RANDOM_STATE = 0


def make_model(settings):
    """A new, untrained gradient boosting model with the given settings."""

    model = HistGradientBoostingRegressor(
        max_iter=MAX_TREES,
        early_stopping=True,
        validation_fraction=EARLY_STOPPING_FRACTION,
        n_iter_no_change=EARLY_STOPPING_PATIENCE,
        random_state=RANDOM_STATE,
        **settings,
    )

    return model


def sample_weights(movies):
    """log(numVotes) per movie, or None when vote weights are switched off."""

    if USE_VOTE_WEIGHTS:
        return np.log1p(movies["numVotes"])
    else:
        return None


def scores(actual, predicted):
    """MAE, RMSE and R² for a set of predictions."""

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return {"MAE": mae, "RMSE": rmse,"R2": r2,}


def all_setting_combinations(grid):
    """Every combination of the values in the grid, as a list of dictionaries."""

    names = list(grid)
    value_lists = grid.values()

    combinations = []

    for values in itertools.product(*value_lists):
        combinations.append(dict(zip(names, values)))

    return combinations


def main(data_folder, results_folder):
    """Run every training step, in order."""
    # Load the data and the list of feature columns
    train = pd.read_csv(os.path.join(data_folder, "train.csv"))
    test = pd.read_csv(os.path.join(data_folder, "test.csv"))

    with open(os.path.join(data_folder, "feature_columns.txt")) as file:
        features = file.read().split()

    print(f"train {len(train):,} rows, test {len(test):,} rows, {len(features)} features\n")


    # Split train by year into a fitting part and a validation part
    fit_movies = train[train["release_year"] < VALIDATION_FROM_YEAR]
    validation_movies = train[train["release_year"] >= VALIDATION_FROM_YEAR]

    last_year = train["release_year"].max()

    print(f"tuning on {len(fit_movies):,} movies (< {VALIDATION_FROM_YEAR}), "f"validating on {len(validation_movies):,} ({VALIDATION_FROM_YEAR}-{last_year})")

    # Try every combination of settings; keep the best one
    tuning_results = []

    for settings in all_setting_combinations(PARAMETER_GRID):

        tuning_model = make_model(settings)

        tuning_model.fit(fit_movies[features], fit_movies[TARGET], sample_weight=sample_weights(fit_movies),)

        validation_predictions = tuning_model.predict(validation_movies[features])
        validation_scores = scores(validation_movies[TARGET], validation_predictions)

        tuning_results.append({**settings, "trees": tuning_model.n_iter_, **validation_scores,})

        print(f"  {settings}  trees {tuning_model.n_iter_:4d}  "f"val MAE {validation_scores['MAE']:.3f}  R2 {validation_scores['R2']:.3f}")

    # Lowest validation error first
    tuning_results = pd.DataFrame(tuning_results).sort_values("MAE")

    best_row = tuning_results.iloc[0]
    best_settings = {}

    for name in PARAMETER_GRID:
        value = best_row[name]

        # Values come back from the table as floats; whole numbers go back to int
        if float(value).is_integer():
            best_settings[name] = int(value)
        else:
            best_settings[name] = float(value)

    print(f"\nbest settings: {best_settings}\n")

    # Retrain the best settings on all of train

    model = make_model(best_settings)

    model.fit(
        train[features],
        train[TARGET],
        sample_weight=sample_weights(train),
    )

    # Score the model on test, next to a baseline that always predicts the average

    predictions = model.predict(test[features])

    train_average = train[TARGET].mean()
    baseline_predictions = np.full(len(test), train_average)

    report = pd.DataFrame({
        "baseline (always predict train average)": scores(test[TARGET], baseline_predictions),
        "model": scores(test[TARGET], predictions),
    }).T

    print("TEST RESULTS (movies from 2018 onward)")
    print(report.round(3).to_string(), "\n")

    errors = (test[TARGET] - predictions).abs()
    within_half_star = (errors <= 0.5).mean()
    within_one_star = (errors <= 1.0).mean()

    print(f"predictions within 0.5 stars: {within_half_star:.0%}, "f"within 1 star: {within_one_star:.0%}\n")

    # Feature importance

    sample_size = min(IMPORTANCE_SAMPLE_SIZE, len(test))
    sample = test.sample(sample_size, random_state=RANDOM_STATE)

    result = permutation_importance(model, sample[features], sample[TARGET], scoring="neg_mean_absolute_error", n_repeats=IMPORTANCE_REPEATS, random_state=RANDOM_STATE,)

    importance = pd.Series(result.importances_mean, index=features)
    importance = importance.sort_values(ascending=False)

    print(f"TOP {TOP_FEATURES_TO_PRINT} FEATURES (increase in MAE when the feature is scrambled)")
    print(importance.head(TOP_FEATURES_TO_PRINT).round(4).to_string(), "\n")


    # Save the model, the test predictions, feature importance and tuning results

    os.makedirs(results_folder, exist_ok=True)

    # The trained model, with the feature list it expects
    joblib.dump({"model": model, "features": features},
        os.path.join(results_folder, "rating_model.joblib"))

    # Predicted vs. actual rating for every test movie
    test_predictions = test[["id", "title", "release_year", TARGET]].copy()
    test_predictions["predicted_rating"] = predictions.round(2)

    test_predictions.to_csv(os.path.join(results_folder, "test_predictions.csv"),index=False)

    # Feature importance.
    importance.rename("mae_increase").to_csv(os.path.join(results_folder, "feature_importance.csv"))

    # Validation score for every combination of settings tried.
    tuning_results.to_csv(os.path.join(results_folder, "tuning_results.csv"),index=False)

    print("saved rating_model.joblib, test_predictions.csv, feature_importance.csv, "f"tuning_results.csv to {results_folder}")


if __name__ == "__main__":
    main(DATA_FOLDER, RESULTS_FOLDER)
