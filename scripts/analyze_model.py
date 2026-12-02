"""
analyze_model.py
Movie Average Review Rating Prediction Model: analysis of how the trained model behaves.

Uses the files written by preprocess_movies.py and train_model.py:
    data/test.csv
    data/feature_columns.txt
    results/rating_model.joblib
    results/test_predictions.csv
    data/raw/TMDB IMDB Movies Dataset Model Ready (version 1).csv   (optional: adds genres and directors to the tables)

Steps (each one is a section of main() below, in this order):
    1. Load the test data, the trained model and its saved test predictions.
    2. Explain every test prediction with SHAP values (one contribution per feature, in stars).
    3. Figure 1: predicted vs. actual rating.
    4. Figure 2: error by type of movie (rating band, votes, track record, genre).
    5. Figure 3: which features drive the predictions (SHAP summary).
    6. Figure 4: how the prediction changes with the six most important features.
    7. Figure 5: why four example movies got the prediction they did.
    8. Tables: error by segment, most/least accurate predictions, and an explanation for every test movie.

Writes everything to results/analysis/.

Setup (once):
    pip install shap

Usage (from anywhere):
    python scripts/analyze_model.py
"""

import os

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm

# Constants
TARGET = "averageRating" # The column the model predicts.

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FOLDER = os.path.join(PROJECT_FOLDER, "data")
RESULTS_FOLDER = os.path.join(PROJECT_FOLDER, "results")
ANALYSIS_FOLDER = os.path.join(RESULTS_FOLDER, "analysis")
RAW_DATA_FILE = os.path.join(DATA_FOLDER, "raw", "TMDB IMDB Movies Dataset Model Ready (version 1).csv")


# Analysis Settings

WELL_KNOWN_VOTES = 10000      # movies with at least this many IMDb votes count as "well-known"
EXACT_ERROR = 0.05            # predictions within this many stars count as exact
LEAST_ACCURATE_TO_LIST = 50   # rows in least_accurate_predictions.csv
PLOT_SAMPLE_SIZE = 6000       # test movies drawn as dots in figures 3 and 4
TOP_FEATURES_TO_PLOT = 12     # features shown in figure 3
RANDOM_STATE = 0

# The four movies explained in figure 5: (title, release year, what happened)
EXAMPLE_MOVIES = [
    ("The Last Duel", 2021, "accurate"),
    ("Suzume", 2022, "accurate"),
    ("Cats", 2019, "over-predicted"),
    ("Mad God", 2022, "under-predicted"),
]

# The six features drawn in figure 4, with the unit shown on each x-axis
EFFECT_FEATURES = {
    "cast_track_mean": "avg. rating of earlier films",
    "production_companies_track_mean": "avg. rating of earlier films",
    "directors_track_mean": "avg. rating of earlier films",
    "overview_score": "text model's predicted rating",
    "runtime": "minutes",
    "release_year": "year",
}


# Figure Settings

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})

BLUE = "#1f5fa8"     # main series / pushed the prediction up
ORANGE = "#d55e00"   # pushed the prediction down
GREY = "#9a9a9a"     # background dots


# Readable names for feature columns
FEATURE_NAMES = {
    "cast_track_mean": "Cast track record", "production_companies_track_mean": "Company track record",
    "overview_score": "Overview text score", "directors_track_mean": "Director track record",
    "runtime": "Runtime", "release_year": "Release year", "budget": "Budget",
    "cast_prior_films": "Cast's earlier films", "directors_prior_films": "Director's earlier films",
    "production_companies_track_best": "Best company record", "directors_track_best": "Best director record",
    "cast_track_best": "Best cast record", "cast_count": "Cast size", "production_companies_count": "Number of companies",
    "overview_length": "Overview length", "spoken_no_language": "No spoken language",
}


def nice_name(feature):
    """Readable name for a feature column: 'genre_tv_movie' -> 'Genre: tv movie'."""

    if feature in FEATURE_NAMES:
        return FEATURE_NAMES[feature]

    if feature.startswith("genre_"):
        return "Genre: " + feature[len("genre_"):].replace("_", " ")

    return feature.replace("_", " ")


def format_value(feature, value):
    """Readable value of a feature for one movie."""

    if pd.isna(value):
        return "none"

    if feature == "budget":
        return f"${value / 1e6:.0f}M"

    if feature.startswith(("genre_", "lang_", "country_", "spoken_")) or feature == "budget_known":
        return "yes" if value == 1 else "no"

    if float(value).is_integer():
        return f"{int(value)}"

    return f"{value:.2f}"


def summarise_groups(movies, groups):
    """Mean absolute error, its 95% confidence interval and the average bias for each group of movies."""

    rows = []

    for label, in_group in groups.items():
        errors = movies.loc[in_group, "abs_error"]
        ci95 = 1.96 * errors.std() / np.sqrt(len(errors))
        bias = movies.loc[in_group, "error"].mean()

        rows.append({"group": label, "n": len(errors), "mae": errors.mean(), "ci95": ci95, "bias": bias})

    return pd.DataFrame(rows)


def top_drivers(shap_row, values_row, k=3):
    """The k features that pushed one movie's prediction up most, and the k that pushed it down most."""

    pushed_up = shap_row[shap_row > 0].sort_values(ascending=False).head(k)
    pushed_down = shap_row[shap_row < 0].sort_values().head(k)

    def describe(contributions):
        return "; ".join(f"{nice_name(f)} = {format_value(f, values_row[f])} ({v:+.2f})" for f, v in contributions.items())

    return describe(pushed_up), describe(pushed_down)


def main(data_folder, results_folder, analysis_folder):
    """Run every analysis step, in order."""
    # Load the test data, the trained model and its saved test predictions
    test = pd.read_csv(os.path.join(data_folder, "test.csv"))

    with open(os.path.join(data_folder, "feature_columns.txt")) as file:
        features = file.read().split()

    bundle = joblib.load(os.path.join(results_folder, "rating_model.joblib"))
    model = bundle["model"]

    saved = pd.read_csv(os.path.join(results_folder, "test_predictions.csv"))

    movies = test.copy()
    movies["predicted"] = saved["predicted_rating"].values
    movies["error"] = movies["predicted"] - movies[TARGET]   # positive = over-predicted
    movies["abs_error"] = movies["error"].abs()

    # Genres and directors for the tables (only in the original dataset)
    if os.path.exists(RAW_DATA_FILE):
        raw = pd.read_csv(RAW_DATA_FILE, usecols=["id", "genres", "directors"])
        movies = movies.merge(raw, on="id", how="left")
    else:
        movies["genres"] = ""
        movies["directors"] = ""
        print(f"note: {RAW_DATA_FILE} not found, so the tables leave out genres and directors")

    os.makedirs(analysis_folder, exist_ok=True)

    print(f"test movies: {len(movies):,} | MAE {movies['abs_error'].mean():.3f}")


    # Explain every test prediction with SHAP values (takes a few minutes)
    explainer = shap.TreeExplainer(model)
    base_value = float(np.ravel(explainer.expected_value)[0])   # the model's average prediction

    shap_values = pd.DataFrame(explainer.shap_values(test[features]), columns=features, index=test.index)
    model_predictions = model.predict(test[features])

    importance = shap_values.abs().mean().sort_values(ascending=False)   # mean effect size per feature, in stars

    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(test), min(PLOT_SAMPLE_SIZE, len(test)), replace=False)

    print(f"SHAP done: base value {base_value:.2f}; most important feature: {importance.index[0]}")


    # Figure 1: predicted vs. actual rating
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.38})

    hexes = ax_a.hexbin(movies[TARGET], movies["predicted"], gridsize=45, extent=(1, 10, 1, 10), mincnt=1, cmap="viridis", norm=LogNorm(), linewidths=0)
    ax_a.plot([1, 10], [1, 10], ls="--", color="black", lw=0.9, label="perfect prediction")
    ax_a.set(xlim=(0.7, 10.1), ylim=(0.7, 10.1), xlabel="Actual IMDb rating", ylabel="Predicted rating")
    ax_a.set_title(f"Predictions span {movies['predicted'].min():.1f} to {movies['predicted'].max():.1f};\n"
                   f"actual ratings span {movies[TARGET].min():.1f} to {movies[TARGET].max():.1f}")
    ax_a.text(0.04, 0.96, f"n = {len(movies):,} test movies", transform=ax_a.transAxes, va="top", fontsize=8)
    ax_a.legend(loc="lower right")
    fig.colorbar(hexes, ax=ax_a, pad=0.02, fraction=0.06).set_label("Movies (log scale)")

    # Mean prediction per half-star bin of the actual rating (bins with fewer than 20 movies left out)
    rating_bin = pd.cut(movies[TARGET], np.arange(1, 10.5, 0.5), right=False)
    by_bin = movies.groupby(rating_bin, observed=True)["predicted"]

    bins = pd.DataFrame({"mid": [b.left + 0.25 for b in by_bin.size().index], "n": by_bin.size().values, "mean": by_bin.mean().values,
                         "q25": by_bin.quantile(0.25).values, "q75": by_bin.quantile(0.75).values})
    bins = bins[bins["n"] >= 20]

    ax_b.plot([1, 10], [1, 10], ls="--", color="black", lw=0.9, label="perfect prediction")
    ax_b.fill_between(bins["mid"], bins["q25"], bins["q75"], color=BLUE, alpha=0.2, lw=0, label="middle 50% of predictions")
    ax_b.plot(bins["mid"], bins["mean"], "o-", color=BLUE, ms=3.5, lw=1.4, label="mean prediction")
    ax_b.set(xlim=(0.7, 10.1), ylim=(0.7, 10.1), xlabel="Actual IMDb rating (half-star bins)", ylabel="Predicted rating")
    ax_b.set_title("High ratings are under-predicted,\nlow ratings over-predicted")
    ax_b.legend(loc="upper left")

    fig.savefig(os.path.join(analysis_folder, "fig1_predicted_vs_actual.png"))
    plt.close(fig)


    # Figure 2: error by type of movie
    rating = movies[TARGET]
    votes = movies["numVotes"]

    by_rating = summarise_groups(movies, {
        "under 4": rating < 4, "4 to 5": (rating >= 4) & (rating < 5), "5 to 6": (rating >= 5) & (rating < 6),
        "6 to 7": (rating >= 6) & (rating < 7), "7 to 8": (rating >= 7) & (rating < 8), "8 or higher": rating >= 8})

    by_votes = summarise_groups(movies, {
        "50 to 99": votes < 100, "100 to 499": (votes >= 100) & (votes < 500), "500 to 1,999": (votes >= 500) & (votes < 2000),
        "2k to 19,999": (votes >= 2000) & (votes < 20000), "20k or more": votes >= 20000})

    by_history = summarise_groups(movies, {
        "director: first film": movies["directors_track_mean"].isna(), "director: earlier films": movies["directors_track_mean"].notna(),
        "cast: no earlier films": movies["cast_track_mean"].isna(), "cast: earlier films": movies["cast_track_mean"].notna(),
        "company: no earlier films": movies["production_companies_track_mean"].isna(),
        "company: earlier films": movies["production_companies_track_mean"].notna(),
        "budget unknown": movies["budget_known"] == 0, "budget known": movies["budget_known"] == 1})

    genre_columns = [column for column in movies.columns if column.startswith("genre_")]
    by_genre = summarise_groups(movies, {nice_name(column)[len("Genre: "):]: movies[column] == 1 for column in genre_columns})
    by_genre = by_genre.sort_values("mae", ascending=False)

    overall_mae = movies["abs_error"].mean()

    fig = plt.figure(figsize=(6.9, 6.4))
    grid = fig.add_gridspec(3, 2, height_ratios=[6, 5, 8], hspace=0.75, wspace=0.75)
    panels = [
        (fig.add_subplot(grid[0, 0]), by_rating, "By actual rating: the extremes\nare hardest"),
        (fig.add_subplot(grid[1, 0]), by_votes, "By IMDb votes: fewest votes\nare hardest"),
        (fig.add_subplot(grid[2, 0]), by_history, "By track record and budget"),
        (fig.add_subplot(grid[:, 1]), by_genre, "By genre (a movie counts in\nevery genre it lists)"),
    ]

    for ax, table, title in panels:
        y = np.arange(len(table))

        ax.errorbar(table["mae"], y, xerr=table["ci95"], fmt="o", color=BLUE, ms=4, elinewidth=1, capsize=0)
        ax.axvline(overall_mae, color="black", ls=":", lw=0.9)
        ax.set_yticks(y, [f"{group}  ({n:,})" for group, n in zip(table["group"], table["n"])])
        ax.invert_yaxis()
        ax.set_xlim(0.3, 1.5)
        ax.set_title(title)
        ax.set_xlabel("Mean absolute error (stars)")

    panels[3][0].text(overall_mae + 0.02, len(by_genre) - 0.2, f"all movies\n{overall_mae:.2f}", fontsize=8, va="bottom")
    panels[3][0].text(0.99, 1.0, "← lower = better", transform=panels[3][0].transAxes, ha="right", va="top", fontsize=8, color="grey")

    fig.savefig(os.path.join(analysis_folder, "fig2_error_by_segment.png"))
    plt.close(fig)


    # Figure 3: which features drive the predictions (SHAP summary)
    top_features = importance.index[:TOP_FEATURES_TO_PLOT]
    colormap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(6.3, 4.6))

    for row_number, feature in enumerate(top_features):
        effects = shap_values[feature].values[sample]
        values = test[feature].values[sample].astype(float)

        # Spread dots vertically by how crowded their position is, so dense areas look wide
        counts, edges = np.histogram(effects, bins=60)
        density = counts[np.clip(np.digitize(effects, edges) - 1, 0, len(counts) - 1)] / counts.max()
        y = row_number + rng.uniform(-1, 1, len(effects)) * 0.38 * np.sqrt(density)

        missing = np.isnan(values)
        percentile = pd.Series(values[~missing]).rank(pct=True).values

        ax.scatter(effects[~missing], y[~missing], s=2.5, c=percentile, cmap=colormap, vmin=0, vmax=1, lw=0, rasterized=True)
        ax.scatter(effects[missing], y[missing], s=2.5, color="#b5b5b5", lw=0, rasterized=True)

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(top_features)), [f"{nice_name(f)}  ({importance[f]:.2f})" for f in top_features])
    ax.invert_yaxis()
    ax.set_xlabel("Effect on predicted rating (stars, SHAP value)")
    ax.set_title("What drives the predictions (grey = missing, (n) = mean effect size in stars)")

    colorbar = fig.colorbar(plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(0, 1)), ax=ax, pad=0.02, fraction=0.04, shrink=0.6, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["low", "high"])
    colorbar.set_label("Feature value")

    fig.savefig(os.path.join(analysis_folder, "fig3_what_drives_predictions.png"))
    plt.close(fig)


    # Figure 4: how the prediction changes with the six most important features
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), sharey=True, gridspec_kw={"wspace": 0.3, "hspace": 0.8})

    for ax, (feature, unit) in zip(axes.flat, EFFECT_FEATURES.items()):
        values = test[feature].values.astype(float)
        effects = shap_values[feature].values

        # Keep the 1st to 99th percentile; leave out movies with no value (no track record)
        low, high = np.nanquantile(values, [0.01, 0.99])
        keep = ~np.isnan(values) & (values >= low) & (values <= high)
        dots = sample[keep[sample]]

        ax.scatter(values[dots], effects[dots], s=2, color=GREY, alpha=0.35, lw=0, rasterized=True)

        # Mean effect per bin (20 equal-count bins; one point per year for release year)
        if feature == "release_year":
            curve = pd.Series(effects[keep]).groupby(values[keep]).mean()
            x_curve, y_curve = curve.index.values, curve.values
        else:
            bin_of = pd.qcut(values[keep], 20, duplicates="drop")
            curve = pd.DataFrame({"value": values[keep], "effect": effects[keep], "bin": bin_of}).groupby("bin", observed=True).mean()
            x_curve, y_curve = curve["value"].values, curve["effect"].values

        ax.plot(x_curve, y_curve, "o-", color=BLUE, ms=2.5, lw=1.4)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xlabel(f"{nice_name(feature)}\n({unit})")
        ax.set_title(f"{y_curve.min():+.1f} to {y_curve.max():+.1f} stars")

    for ax in axes[:, 0]:
        ax.set_ylabel("Effect on prediction (stars)")

    fig.suptitle("How the predicted rating changes with each feature", x=0.06, ha="left", y=1.04)

    fig.savefig(os.path.join(analysis_folder, "fig4_feature_effects.png"))
    plt.close(fig)


    # Figure 5: why four example movies got the prediction they did
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.6), gridspec_kw={"wspace": 0.95, "hspace": 0.85})

    for ax, (title, year, outcome) in zip(axes.flat, EXAMPLE_MOVIES):
        match = movies.index[(movies["title"] == title) & (movies["release_year"] == year)]

        if len(match) == 0:
            ax.set_axis_off()
            ax.set_title(f"{title} ({year}) not in the test set")
            continue

        i = match[0]
        contributions = shap_values.loc[i].sort_values(key=np.abs, ascending=False)

        bar_values = list(contributions.values[:6]) + [contributions.values[6:].sum()]
        bar_labels = [f"{nice_name(f)} = {format_value(f, test.loc[i, f])}" for f in contributions.index[:6]] + [f"other {len(contributions) - 6} features"]
        y = np.arange(len(bar_values))

        ax.barh(y, bar_values, color=[BLUE if v > 0 else ORANGE for v in bar_values], height=0.65)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y, bar_labels)
        ax.invert_yaxis()

        limit = max(0.8, np.abs(bar_values).max() * 1.15)
        ax.set_xlim(-limit, limit)

        actual = movies.loc[i, TARGET]
        predicted = movies.loc[i, "predicted"]

        ax.set_title(f"{title} ({year}), {outcome}\npredicted {predicted:.1f}, actual {actual:.1f}")
        ax.set_xlabel("Effect on prediction (stars)")
        ax.text(0.5, -0.42, f"base {base_value:.2f} + bars = {model_predictions[i]:.2f}", transform=ax.transAxes, ha="center", fontsize=8)

    fig.suptitle("Why four movies got their prediction (blue = pushed up, orange = pushed down)", x=0.02, ha="left", y=1.04)

    fig.savefig(os.path.join(analysis_folder, "fig5_example_movies_explained.png"))
    plt.close(fig)


    # Tables: error by segment
    segments = pd.concat([by_rating.assign(segment="actual rating"), by_votes.assign(segment="IMDb votes"),
                          by_history.assign(segment="track record / budget"), by_genre.assign(segment="genre")])

    segments[["segment", "group", "n", "mae", "ci95", "bias"]].round(4).to_csv(os.path.join(analysis_folder, "error_by_segment.csv"), index=False)

    # Tables: an explanation for every test movie
    explanations = movies[["id", "title", "release_year", "genres", "directors", "numVotes", TARGET, "predicted", "error"]].copy()

    pushed_up, pushed_down = [], []

    for i in movies.index:
        up, down = top_drivers(shap_values.loc[i], test.loc[i])
        pushed_up.append(up)
        pushed_down.append(down)

    explanations["pushed_up_by"] = pushed_up
    explanations["pushed_down_by"] = pushed_down
    explanations = explanations.rename(columns={TARGET: "actual_rating", "predicted": "predicted_rating", "error": "error_pred_minus_actual"})
    explanations = explanations.round({"predicted_rating": 2, "error_pred_minus_actual": 2})

    explanations.to_csv(os.path.join(analysis_folder, "prediction_explanations.csv"), index=False)

    # Tables: most accurate (well-known movies predicted within EXACT_ERROR) and least accurate predictions
    exact = (movies["abs_error"] <= EXACT_ERROR) & (movies["numVotes"] >= WELL_KNOWN_VOTES)
    most_accurate = explanations[exact].sort_values("numVotes", ascending=False)
    least_accurate = explanations.loc[movies["abs_error"].sort_values(ascending=False).index[:LEAST_ACCURATE_TO_LIST]]

    most_accurate.to_csv(os.path.join(analysis_folder, "most_accurate_predictions.csv"), index=False)
    least_accurate.to_csv(os.path.join(analysis_folder, "least_accurate_predictions.csv"), index=False)

    print(f"most accurate well-known movies: {len(most_accurate)} | least accurate listed: {len(least_accurate)}")
    print(f"saved 5 figures and 4 tables to {analysis_folder}")


if __name__ == "__main__":
    main(DATA_FOLDER, RESULTS_FOLDER, ANALYSIS_FOLDER)
