"""
preprocess_movies.py
Movie Average Review Rating Prediction Model: preprocessing.

Turns the original dataset into the model-ready files used by train_model.py:
    data/train.csv              movies released before TEST_FROM_YEAR
    data/test.csv               movies released in TEST_FROM_YEAR or later
    data/feature_columns.txt    the columns to use as model inputs (one per line)
    data/preprocessing_log.txt  a summary of every step (for the cleaning log)

Steps (each one is a section of main() below, in this order):
    1.  Budget: 0 -> missing (NaN), plus a budget_known flag (1/0). Budgets under $1,000 are kept.
    2.  Revenue: dropped (only known after release).
    3.  Runtime: left unchanged.
    4.  Garbled text repaired in all text columns ("TomÃ¡Å¡" -> "Tomáš").
    5.  Suffixes split off by commas rejoined ("Harry Carey, Jr." -> "Harry Carey Jr.",
        "Pathé, Ltd." -> "Pathé Ltd.").
    6.  release_date -> release_year and release_month.
    7.  genres -> one 0/1 column per genre.
    8.  original_language -> 0/1 columns for the top languages, plus lang_other.
    9.  production_countries / spoken_languages -> 0/1 columns for the top values,
        plus *_other (a value outside the top list) and *_unknown (the field was empty).
    10. Track records for cast, directors and production companies: the average rating
        of each name's films released in EARLIER months, pulled toward the overall average
        when there are only a few. Per movie: <column>_track_mean, _track_best,
        _prior_films and _count. Blank (NaN) when nobody listed has an earlier film.
    11. Train/test split by release year.
    12. overview -> overview_score (a TF-IDF + ridge text model's predicted rating) and
        overview_length. Train movies are scored by text models that never saw them;
        test movies by a text model trained on all of train.
    13. Drop the raw text columns, list the feature columns and save.

Kept in the files but NOT model inputs: id, title, tconst, averageRating (the target),
and the post-release columns vote_average, vote_count, weightedRating, numVotes and
popularity. numVotes can be used as a sample weight.

Usage (from anywhere):
    python scripts/preprocess_movies.py
Reads RAW_DATA_FILE and writes to data/.
"""

import os
import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

# Constants
TARGET = "averageRating" # The column the model predicts.

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_FILE = os.path.join(PROJECT_FOLDER, "data", "raw", "TMDB IMDB Movies Dataset Model Ready (version 1).csv")
OUTPUT_FOLDER = os.path.join(PROJECT_FOLDER, "data")

TEST_FROM_YEAR = 2018 # Movies from this year onward go to test


# Encoding Settings

TOP_ORIGINAL_LANGUAGES = 15   # languages that get their own column; the rest go to lang_other
TOP_COUNTRIES = 20            # countries that get their own column; the rest go to country_other
TOP_SPOKEN_LANGUAGES = 20     # spoken languages that get their own column; the rest go to spoken_other

TRACK_RECORD_COLUMNS = ["cast", "directors", "production_companies"]
TRACK_RECORD_SHRINK = 3       # like adding this many "average" films to everyone's history


# Overview Text Model Settings

OVERVIEW_FOLDS = 5              # groups train is split into when scoring overviews
OVERVIEW_MAX_FEATURES = 30000   # keep the 30,000 most common words and phrases
OVERVIEW_NGRAM_RANGE = (1, 2)   # single words and two-word phrases
OVERVIEW_MIN_DOCUMENTS = 3      # ignore words that appear in fewer than 3 overviews
OVERVIEW_RIDGE_ALPHA = 3.0      # higher = more cautious about rare words
RANDOM_STATE = 0


# Column Lists

# Text columns that get garbled-text repair
TEXT_COLUMNS = ["title", "overview", "genres", "production_companies", "production_countries",
                "spoken_languages", "keywords", "directors", "writers", "cast"]

# Columns of people's names (for rejoining "Jr.", "Sr.", "III", ...)
NAME_COLUMNS = ["cast", "writers", "directors"]

# Raw text columns removed at the end, after their features are built
DROP_TEXT_COLUMNS = ["cast", "directors", "production_companies", "writers", "keywords", "overview"]

# Columns kept in the files but never used as model inputs
NOT_FEATURES = [
    "id", "title", "tconst",   # identifiers
    TARGET,                    # the target
    "vote_average", "vote_count", "weightedRating", "numVotes", "popularity",   # only known after release
]


# Text Repair Patterns
# Garbled text = UTF-8 bytes wrongly read as Windows-1252, e.g. "á" shows up as "Ã¡".
# Runs of suspect characters are turned back into bytes; if those bytes are valid UTF-8
# (and give plausible characters) the run is replaced. Real accented text is left alone.

CP1252_EXTRA_CHARACTERS = "€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"

# Two or more characters in a row that could be mis-read bytes
SUSPECT_RUN_PATTERN = re.compile("[\u0080-ÿ" + re.escape(CP1252_EXTRA_CHARACTERS) + "]{2,}")

# A repair is only accepted if it gives characters from common scripts.
# This stops false "repairs" such as 'Soleil Ô”' -> 'Soleil Ԕ'.
PLAUSIBLE_TEXT_PATTERN = re.compile(
    "^["
    " -ɏ"     # Latin
    "Ͱ-ӿ"     # Greek and Cyrillic
    "֐-ۿ"     # Hebrew and Arabic
    "ऀ-෿"     # Indic scripts
    " -⁯"     # general punctuation
    "₠-⃏"     # currency symbols
    "℀-⅏"     # letter-like symbols
    "　-鿿"     # CJK (Chinese, Japanese)
    "가-힯"     # Korean
    "＀-￯"     # full-width forms
    "]+$"
)

# Leftovers the general repair can't recover
MANUAL_TEXT_FIXES = {
    "Ã¢â'¬Â¦": "…",    # doubly garbled ellipsis
    "â€": "”",            # closing quote whose last byte was lost
}

CONTROL_CHARACTER_PATTERN = re.compile("[\u0080-\u009f]") # stray Windows-1252 control characters


# Suffix Patterns
# Lists are comma-separated, so "Harry Carey, Jr." gets split into "Harry Carey" and "Jr.".

NAME_SUFFIX_PATTERN = re.compile(r",\s*(Jr\.?|Sr\.?|II|III|IV)(?=\s*,|\s*$)")

COMPANY_SUFFIX_PATTERN = re.compile(
    r",\s*("
    r"Inc\.?|Ltd\.?|LLC|L\.L\.C\.|S\.A\.|S\.L\.|S\.r\.l\.|Co\.|Corp\.|GmbH"
    r"|Pvt\.? Ltd\.?|PLC|AG|AB|AS|SA"
    r")(?=\s*,|\s*$)"
)


def characters_to_bytes(run):
    """Turn a run of mis-read characters back into the bytes they came from."""

    byte_values = bytearray()

    for character in run:
        if ord(character) < 256:
            byte_values.append(ord(character))
        else:
            byte_values += character.encode("cp1252")

    return bytes(byte_values)


def repair_suspect_run(match):
    """Repair one suspect run if it decodes to plausible text; otherwise keep it."""

    run = match.group(0)

    try:
        repaired = characters_to_bytes(run).decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return run

    if PLAUSIBLE_TEXT_PATTERN.match(repaired):
        return repaired
    else:
        return run


def replace_control_character(match):
    """Map a stray control character to its Windows-1252 meaning (\\x92 -> ’), or delete it."""

    try:
        return bytes([ord(match.group(0))]).decode("cp1252")
    except UnicodeDecodeError:
        return ""


def repair_text(value):
    """Repair garbled characters in one text value. Non-text values pass through."""

    if not isinstance(value, str):
        return value

    # Repeat until nothing changes, in case the text was garbled twice
    previous_value = None

    while previous_value != value:
        previous_value = value
        value = SUSPECT_RUN_PATTERN.sub(repair_suspect_run, value)

    for garbled, fixed in MANUAL_TEXT_FIXES.items():
        value = value.replace(garbled, fixed)

    value = CONTROL_CHARACTER_PATTERN.sub(replace_control_character, value)

    value = value.replace("'’", "’") # "It'\x92s" becomes "It'’s" above; collapse the doubled apostrophe

    return value


def join_name_suffixes(value):
    """'Harry Carey, Jr., John Wayne' -> 'Harry Carey Jr., John Wayne'"""

    if not isinstance(value, str):
        return value

    return NAME_SUFFIX_PATTERN.sub(r" \1", value)


def join_company_suffixes(value):
    """'Pathé, Ltd., Gaumont' -> 'Pathé Ltd., Gaumont'"""

    if not isinstance(value, str):
        return value

    return COMPANY_SUFFIX_PATTERN.sub(r" \1", value)


def count_changed_rows(before, after):
    """How many values differ between two versions of a column."""

    changed = before.fillna("") != after.fillna("")

    return int(changed.sum())


def slug(text):
    """Make a safe column name: 'United States of America' -> 'united_states_of_america'"""

    lowercase = str(text).lower()
    underscored = re.sub(r"[^0-9a-z]+", "_", lowercase)

    return underscored.strip("_")


def split_comma_list(text):
    """'Drama, Comedy' -> ['Drama', 'Comedy']"""

    items = []

    for item in text.split(","):
        item = item.strip()

        if item:
            items.append(item)

    return items


def split_list(series):
    """Split every value in a column into a list. Missing values become []."""

    return series.fillna("").apply(split_comma_list)


def unique_list(series):
    """Like split_list, but a name listed twice on the same movie counts once."""

    def remove_duplicates(items):
        return list(dict.fromkeys(items))

    return split_list(series).apply(remove_duplicates)


def multi_hot(lists, prefix, top_n=None, add_other=False, add_unknown=False):
    """
    One 0/1 column per value in a column of lists, e.g. ['Drama', 'Comedy'].

    prefix       start of each new column name, e.g. "genre" -> genre_drama
    top_n        keep only the N most common values (None = keep all)
    add_other    add <prefix>_other: 1 if the row has a value outside the top N
    add_unknown  add <prefix>_unknown: 1 if the row's list is empty

    Returns the new columns and the values that got their own column.
    """

    value_counts = lists.explode().dropna().value_counts() # most common first

    if top_n is None:
        kept_values = list(value_counts.index)
    else:
        kept_values = list(value_counts.index[:top_n])

    kept_set = set(kept_values)

    new_columns = {}

    # One column per kept value
    for value in kept_values:

        def has_value(items, value=value):
            return int(value in items)

        new_columns[f"{prefix}_{slug(value)}"] = lists.apply(has_value)

    # Any value outside the kept list
    if add_other:

        def has_other_value(items):
            return int(any(item not in kept_set for item in items))

        new_columns[f"{prefix}_other"] = lists.apply(has_other_value)

    # Empty list (the field was blank)
    if add_unknown:

        def is_empty(items):
            return int(len(items) == 0)

        new_columns[f"{prefix}_unknown"] = lists.apply(is_empty)

    encoded = pd.DataFrame(new_columns, index=lists.index)

    return encoded, kept_values


def track_record(df, column, global_mean):
    """Track-record features for one column: _track_mean, _track_best, _prior_films, _count."""

    # One row per (movie, name) pair
    name_lists = unique_list(df[column])
    names_per_movie = name_lists.str.len()

    release_period = (df["release_year"] * 12 + df["release_month"]).to_numpy() # months, so "earlier" is a simple comparison
    ratings = df[TARGET].to_numpy()

    movie_row = np.repeat(np.arange(len(df)), names_per_movie)

    if len(movie_row):
        all_names = np.concatenate(name_lists.to_numpy())
    else:
        all_names = []

    pairs = pd.DataFrame({"row": movie_row, "name": all_names, "period": release_period[movie_row], "rating": ratings[movie_row]})

    # Each name's running totals, counting EARLIER months only
    by_month = pairs.groupby(["name", "period"])["rating"].agg(["sum", "count"]).reset_index()
    by_month = by_month.sort_values(["name", "period"])

    running_sum = by_month.groupby("name")["sum"].cumsum()
    running_count = by_month.groupby("name")["count"].cumsum()

    # Subtracting this month's films leaves only the earlier months
    by_month["prior_sum"] = running_sum - by_month["sum"]
    by_month["prior_count"] = running_count - by_month["count"]

    pairs = pairs.merge(by_month[["name", "period", "prior_sum", "prior_count"]], on=["name", "period"], how="left")

    # Track record, pulled toward the overall average
    shrink = TRACK_RECORD_SHRINK

    pairs["track"] = (pairs["prior_sum"] + shrink * global_mean) / (pairs["prior_count"] + shrink)

    pairs.loc[pairs["prior_count"] == 0, "track"] = np.nan # no earlier films = no track record

    # Summarize all the names on each movie
    stats = pairs.groupby("row").agg(
        track_mean=("track", "mean"),
        track_best=("track", "max"),
        prior_films=("prior_count", "sum"),
        count=("name", "size"),
    )
    stats = stats.reindex(range(len(df)))

    # Movies with nobody listed: 0 earlier films, 0 names
    stats["prior_films"] = stats["prior_films"].fillna(0).astype(int)
    stats["count"] = stats["count"].fillna(0).astype(int)

    stats.columns = [f"{column}_{name}" for name in stats.columns]
    stats.index = df.index

    return stats


def make_overview_model():
    """A new TF-IDF vectorizer and ridge regression with the settings above."""

    vectorizer = TfidfVectorizer(max_features=OVERVIEW_MAX_FEATURES, ngram_range=OVERVIEW_NGRAM_RANGE,
                                 min_df=OVERVIEW_MIN_DOCUMENTS, sublinear_tf=True)

    model = Ridge(alpha=OVERVIEW_RIDGE_ALPHA)

    return vectorizer, model


def overview_scores(train, test):
    """Predicted rating from the overview text: out-of-fold for train, full-train model for test."""

    train_text = train["overview"].fillna("")
    test_text = test["overview"].fillna("")
    train_ratings = train[TARGET].to_numpy()

    # Train: each group is scored by a model trained on the other groups
    train_scores = np.zeros(len(train))

    folds = KFold(OVERVIEW_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for fit_rows, score_rows in folds.split(train_text):

        vectorizer, model = make_overview_model()

        model.fit(vectorizer.fit_transform(train_text.iloc[fit_rows]), train_ratings[fit_rows])

        train_scores[score_rows] = model.predict(vectorizer.transform(train_text.iloc[score_rows]))

    # Test: one model trained on all of train
    vectorizer, model = make_overview_model()

    model.fit(vectorizer.fit_transform(train_text), train_ratings)

    test_scores = model.predict(vectorizer.transform(test_text))

    return train_scores, test_scores


def main(raw_data_file, output_folder):
    """Run every preprocessing step, in order."""
    # Load the original dataset
    df = pd.read_csv(raw_data_file)

    log = []
    log.append(f"Start: {len(df):,} rows x {df.shape[1]} columns")


    # Budget: 0 means unknown, so set it to missing and add a budget_known flag
    budget_is_known = df["budget"] > 0

    df["budget_known"] = budget_is_known.astype(int)
    df["budget"] = df["budget"].where(budget_is_known, np.nan)

    zeros_replaced = int((df["budget_known"] == 0).sum())
    budgets_known = int(df["budget_known"].sum())
    small_budgets = int((df["budget"] < 1000).sum())

    log.append(f"budget: {zeros_replaced:,} zeros set to missing; {budgets_known:,} known (kept {small_budgets:,} under $1,000)")

    # Revenue: only known after release, so drop it
    df = df.drop(columns=["revenue"])

    log.append("revenue: column dropped")

    # Runtime: left as it is (including very long films like Cinématon)
    log.append(f"runtime: unchanged (range {df['runtime'].min()}-{df['runtime'].max()} min)")


    # Repair garbled text in every text column
    for column in TEXT_COLUMNS:

        before = df[column].copy()
        df[column] = df[column].apply(repair_text)

        changed = count_changed_rows(before, df[column])

        if changed:
            log.append(f"garbled text: repaired {changed:,} rows in {column}")


    # Rejoin suffixes the comma-separated lists split off: people's names
    for column in NAME_COLUMNS:

        before = df[column].copy()
        df[column] = df[column].apply(join_name_suffixes)

        changed = count_changed_rows(before, df[column])

        if changed:
            log.append(f"name suffixes: rejoined in {changed:,} rows of {column}")

    # Rejoin suffixes: company names
    before = df["production_companies"].copy()
    df["production_companies"] = df["production_companies"].apply(join_company_suffixes)

    changed = count_changed_rows(before, df["production_companies"])

    if changed:
        log.append(f"company suffixes (Ltd., Inc., ...): rejoined in {changed:,} rows of production_companies")


    # Release date -> release_year and release_month (in the same position)
    dates = pd.to_datetime(df["release_date"], format="mixed", errors="coerce")

    unreadable_dates = int(dates.isna().sum())

    if unreadable_dates:
        raise ValueError(f"{unreadable_dates} release dates could not be parsed")

    df.insert(df.columns.get_loc("release_date"), "release_year", dates.dt.year.astype(int))
    df.insert(df.columns.get_loc("release_date"), "release_month", dates.dt.month.astype(int))

    df = df.drop(columns=["release_date"])

    log.append(f"release_date -> release_year ({df['release_year'].min()}-{df['release_year'].max()}) and release_month; release_date dropped")


    # Genres -> one 0/1 column per genre
    genre_lists = split_list(df["genres"])

    def has_duplicate(items):
        return len(items) != len(set(items))

    duplicate_genre_rows = int(genre_lists.apply(has_duplicate).sum()) # rows listing the same genre twice

    genre_columns, genres = multi_hot(genre_lists, "genre")

    log.append(f"genres -> {len(genres)} genre_* columns: {', '.join(genres)}")

    if duplicate_genre_rows:
        log.append(f"genres: {duplicate_genre_rows} rows listed a genre twice (counted once)")


    # Original language -> 0/1 columns for the top languages, plus lang_other
    language = df["original_language"]

    top_languages = language.value_counts().index[:TOP_ORIGINAL_LANGUAGES]

    grouped_language = language.where(language.isin(top_languages), "other")

    language_columns = pd.get_dummies(grouped_language, prefix="lang", dtype=int)

    # Clean column names, then order them: most common language first, "other" last
    language_columns.columns = ["lang_" + slug(name[len("lang_"):]) for name in language_columns.columns]

    column_order = [f"lang_{slug(code)}" for code in top_languages] + ["lang_other"]
    language_columns = language_columns[column_order]

    log.append(f"original_language -> top {TOP_ORIGINAL_LANGUAGES} + lang_other ({int(language_columns['lang_other'].sum()):,} rows in other)")


    # Production countries -> top N + other + unknown
    country_columns, countries = multi_hot(split_list(df["production_countries"]), prefix="country",
                                           top_n=TOP_COUNTRIES, add_other=True, add_unknown=True)

    country_other = int(country_columns["country_other"].sum())
    country_unknown = int(country_columns["country_unknown"].sum())

    log.append(f"production_countries -> top {TOP_COUNTRIES} + country_other ({country_other:,}) + country_unknown ({country_unknown:,})")

    # Spoken languages -> top N + other + unknown
    spoken_columns, spoken_languages = multi_hot(split_list(df["spoken_languages"]), prefix="spoken",
                                                 top_n=TOP_SPOKEN_LANGUAGES, add_other=True, add_unknown=True)

    spoken_other = int(spoken_columns["spoken_other"].sum())
    spoken_unknown = int(spoken_columns["spoken_unknown"].sum())

    log.append(f"spoken_languages -> top {TOP_SPOKEN_LANGUAGES} + spoken_other ({spoken_other:,}) + spoken_unknown ({spoken_unknown:,})")

    # Swap the original text columns for the new 0/1 columns
    df = df.drop(columns=["genres", "original_language", "production_countries", "spoken_languages"])
    df = pd.concat([df, genre_columns, language_columns, country_columns, spoken_columns], axis=1)


    # Track records for cast, directors and production companies
    is_train = df["release_year"] < TEST_FROM_YEAR

    global_mean = df.loc[is_train, TARGET].mean() # the "average film" short track records are pulled toward (training years only)

    for column in TRACK_RECORD_COLUMNS:

        stats = track_record(df, column, global_mean)
        df = pd.concat([df, stats], axis=1)

        has_track_record = stats[f"{column}_track_mean"].notna()
        train_share = has_track_record[is_train].mean()
        test_share = has_track_record[~is_train].mean()

        log.append(f"{column} track record -> {', '.join(stats.columns)}; "f"movies with a track record: train {train_share:.0%}, test {test_share:.0%}")


    # Split by release year: train before TEST_FROM_YEAR, test from that year on
    train = df[is_train].copy()
    test = df[~is_train].copy()

    log.append(f"split: train = released before {TEST_FROM_YEAR} ({len(train):,} rows), "f"test = {TEST_FROM_YEAR} and later ({len(test):,} rows)")


    # Overview -> overview_score (text model prediction) and overview_length
    train_scores, test_scores = overview_scores(train, test)

    train["overview_score"] = train_scores
    test["overview_score"] = test_scores

    train["overview_length"] = train["overview"].fillna("").str.len()
    test["overview_length"] = test["overview"].fillna("").str.len()

    log.append(f"overview -> overview_score (TF-IDF + ridge, {OVERVIEW_FOLDS}-fold out-of-fold on train) and overview_length")


    # Drop the raw text columns and list the model's feature columns
    train = train.drop(columns=DROP_TEXT_COLUMNS)
    test = test.drop(columns=DROP_TEXT_COLUMNS)

    log.append(f"dropped text columns: {', '.join(DROP_TEXT_COLUMNS)}")

    features = [column for column in train.columns if column not in NOT_FEATURES]

    log.append(f"End: train {train.shape[0]:,} x {train.shape[1]}, test {test.shape[0]:,} x {test.shape[1]}; "f"{len(features)} feature columns (listed in feature_columns.txt)")


    # Save the train/test files, the feature list and the log
    os.makedirs(output_folder, exist_ok=True)

    train.to_csv(os.path.join(output_folder, "train.csv"), index=False)
    test.to_csv(os.path.join(output_folder, "test.csv"), index=False)

    with open(os.path.join(output_folder, "feature_columns.txt"), "w") as file:
        file.write("\n".join(features) + "\n")

    with open(os.path.join(output_folder, "preprocessing_log.txt"), "w") as file:
        file.write("\n".join(log) + "\n")

    print("\n".join(log))
    print(f"Saved train.csv, test.csv, feature_columns.txt and preprocessing_log.txt to {output_folder}")


if __name__ == "__main__":
    main(RAW_DATA_FILE, OUTPUT_FOLDER)
