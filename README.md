# Movie Average Rating Prediction Model
Primo and Peshal

Predicts a movie's IMDb average rating (averageRating) from information known before release.

## Folders

- `data/`: model-ready data made by `preprocess_movies.py`
  - `raw/`: the original dataset (input to `preprocess_movies.py`)
  - `train.csv`: movies released before 2018 (113,812)
  - `test.csv`: movies released 2018 and later (26,438)
  - `feature_columns.txt`: the 98 columns used as model inputs
- `scripts/`
  - `preprocess_movies.py`: cleans the original dataset and builds the features
  - `train_model.py`: tunes, trains and evaluates the model
  - `analyze_model.py`: explains the model's predictions (needs `pip install shap`)
- `results/`: outputs of `train_model.py`
  - `rating_model.joblib`: the trained model
  - `test_predictions.csv`: predicted vs. actual rating for every test movie
  - `feature_importance.csv`: how much each feature matters
  - `tuning_results.csv`: validation scores for each setting tried
  - `analysis/`: figures and tables from `analyze_model.py` (accuracy by type of movie, what drives predictions, most and least accurate movies)
- `docs/`: project write-up

## How to run

From this folder:

1. Rebuild the data (only needed if the cleaning changes). Put the original
   `TMDB IMDB Movies Dataset Model Ready (version 1).csv` in `data/raw/`, then run:
   `python scripts/preprocess_movies.py`
2. Train and evaluate:
   `python scripts/train_model.py`
3. Analyze the trained model (about 5 minutes):
   `python scripts/analyze_model.py`

## Current results (test set, movies from 2018 onward)

| | Average error (stars) | R² |
|---|---|---|
| Always predict the average | 1.00 | 0.00 |
| Gradient boosting model | 0.65 | 0.54 |
