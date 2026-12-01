"""
preprocess_movies.py
Movie Average Review Rating Prediction Model: preprocessing.

Turns the original dataset into model-ready train and test files.

Input:
    TMDB_IMDB_Movies_Dataset_Model_Ready (version 1).csv

Output folder:
    train.csv              movies released before TEST_FROM_YEAR
    test.csv               movies released in TEST_FROM_YEAR or later
    feature_columns.txt    the columns to use as model inputs (one per line)
    preprocessing_log.txt  a summary of every step (for the cleaning log)

Steps (each one is a function below, in this order):

    Cleaning
        1.  Budget:          0 -> missing (NaN), plus a budget_known flag (1/0).
                             Small budgets (< $1,000) are kept.
        2.  Revenue:         dropped (only known after release).
        3.  Runtime:         left unchanged.
        4.  Garbled text:    repaired in all text columns ("TomÃ¡Å¡" -> "Tomáš").
        5.  Split suffixes:  rejoined.
                             cast / writers / directors: "Harry Carey, Jr." -> "Harry Carey Jr."
                             production_companies:       "Pathé, Ltd."     -> "Pathé Ltd."

    Encoding
        6.  release_date          -> release_year and release_month (integers).
        7.  genres                -> one 0/1 column per genre (genre_*).
        8.  original_language     -> 0/1 columns for the top languages, plus lang_other.
        9.  production_countries  -> 0/1 columns for the top values,
            spoken_languages         plus *_other (a value outside the top list)
                                     and *_unknown (the field was empty).

    Track records (cast, directors, production_companies)
        10. For every person/company on a movie: the average rating of their
            films released in EARLIER months (never the movie itself or later
            ones), pulled toward the overall average when they have only a few
            earlier films. Per movie:
                <column>_track_mean    average track record of the people with earlier films
                <column>_track_best    best track record among them
                <column>_prior_films   total earlier films across everyone listed
                <column>_count         how many people/companies are listed
            Track records are blank (NaN) when nobody listed has an earlier film.

    Split and overview
        11. Train/test split by release year: train < TEST_FROM_YEAR <= test.
        12. overview -> overview_score: the predicted rating from a TF-IDF + ridge
            regression text model, plus overview_length (0 = no overview).
            Train rows are scored "out of fold" (by a text model that never saw
            them); test rows by a text model trained on all of train.

    Finishing
        13. Drop the raw text columns and list the feature columns.

Kept in the files but NOT model inputs (see feature_columns.txt):
    id, title, tconst, averageRating (the target), and the post-release columns
    vote_average, vote_count, weightedRating, numVotes, popularity.
    numVotes can be used as a sample weight.

Usage:
    python preprocess_movies.py input.csv output_folder
"""

import os
import re
import sys

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


# =============================================================================
# SETTINGS
# Change these to adjust how the data is prepared.
# =============================================================================

# The column the model predicts.
TARGET = "averageRating"


# ----- Train / test split ----------------------------------------------------

# Movies released before this year go to train; this year and later go to test.
TEST_FROM_YEAR = 2018


# ----- How many categories get their own 0/1 column --------------------------
# Everything outside the top N is grouped into an "other" column.

TOP_ORIGINAL_LANGUAGES = 15
TOP_COUNTRIES = 20
TOP_SPOKEN_LANGUAGES = 20


# ----- Track records ---------------------------------------------------------

# Columns that get track-record features.
TRACK_RECORD_COLUMNS = [
    "cast",
    "directors",
    "production_companies",
]

# How strongly a short track record is pulled toward the overall average.
# Works like adding this many "average" films to everyone's history.
TRACK_RECORD_SHRINK = 3


# ----- Overview text score ---------------------------------------------------

# Number of groups the training movies are split into when scoring overviews.
OVERVIEW_FOLDS = 5

# TF-IDF settings: which words/phrases are counted.
OVERVIEW_MAX_FEATURES = 30000      # keep the 30,000 most common words and phrases
OVERVIEW_NGRAM_RANGE = (1, 2)      # single words and two-word phrases
OVERVIEW_MIN_DOCUMENTS = 3         # ignore words that appear in fewer than 3 overviews

# Ridge regression strength (higher = more cautious about rare words).
OVERVIEW_RIDGE_ALPHA = 3.0


# ----- Reproducibility -------------------------------------------------------

RANDOM_STATE = 0


# ----- Column lists ----------------------------------------------------------

# Text columns that get garbled-text repair.
TEXT_COLUMNS = [
    "title",
    "overview",
    "genres",
    "production_companies",
    "production_countries",
    "spoken_languages",
    "keywords",
    "directors",
    "writers",
    "cast",
]

# Columns of people's names (for rejoining "Jr.", "Sr.", "III", ...).
NAME_COLUMNS = [
    "cast",
    "writers",
    "directors",
]

# Raw text columns removed at the end (after their features are built).
DROP_TEXT_COLUMNS = [
    "cast",
    "directors",
    "production_companies",
    "writers",
    "keywords",
    "overview",
]

# Columns kept in the files but never used as model inputs.
NOT_FEATURES = [
    # identifiers
    "id",
    "title",
    "tconst",

    # the target
    TARGET,

    # only known after release
    "vote_average",
    "vote_count",
    "weightedRating",
    "numVotes",
    "popularity",
]


# =============================================================================
# TEXT REPAIR
# Garbled text = UTF-8 bytes that were wrongly read as Windows-1252 / Latin-1.
# For example "á" (bytes C3 A1) shows up as "Ã¡".
#
# Method: find runs of characters that could be mis-read bytes, turn them back
# into bytes, and check whether those bytes are valid UTF-8. If they are, the
# run was garbled and is replaced. Legitimate accented text ("Åsa", "Øvredal",
# "Tomáš") is not valid UTF-8 as bytes, so it is left alone.
# =============================================================================

# Characters that Windows-1252 uses for bytes 0x80-0x9F.
CP1252_EXTRA_CHARACTERS = "€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"

# Two or more characters in a row that could be mis-read bytes.
SUSPECT_RUN_PATTERN = re.compile(
    "[\u0080-ÿ" + re.escape(CP1252_EXTRA_CHARACTERS) + "]{2,}"
)

# A repair is only accepted if every repaired character comes from a common
# script: Latin, Greek, Cyrillic, Hebrew/Arabic, Indic, punctuation, currency,
# letter-like symbols, CJK, Korean, full-width forms.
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

# Leftovers the general repair can't recover, because a byte was lost or the
# text was garbled twice.
MANUAL_TEXT_FIXES = {
    "Ã¢â'¬Â¦": "…",    # doubly garbled ellipsis
    "â€": "”",            # closing quote whose last byte was lost
}

# Stray Windows-1252 control characters (U+0080 to U+009F).
CONTROL_CHARACTER_PATTERN = re.compile("[\u0080-\u009f]")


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
    """Map a stray control character to its Windows-1252 meaning (\\x92 -> ’),
    or delete it if it has none."""

    character = match.group(0)

    try:
        return bytes([ord(character)]).decode("cp1252")
    except UnicodeDecodeError:
        return ""


def repair_text(value):
    """Repair garbled characters in one text value. Non-text values pass through."""

    if not isinstance(value, str):
        return value

    # Repeat until nothing changes, in case the text was garbled twice.
    previous_value = None

    while previous_value != value:
        previous_value = value
        value = SUSPECT_RUN_PATTERN.sub(repair_suspect_run, value)

    for garbled, fixed in MANUAL_TEXT_FIXES.items():
        value = value.replace(garbled, fixed)

    value = CONTROL_CHARACTER_PATTERN.sub(replace_control_character, value)

    # "It'\x92s" becomes "It'’s" above; collapse the doubled apostrophe.
    value = value.replace("'’", "’")

    return value


# =============================================================================
# SUFFIX REPAIR
# Lists are comma-separated, so a name like "Harry Carey, Jr." gets split into
# "Harry Carey" and "Jr.". These patterns find a suffix right after a comma and
# rejoin it with a space.
# =============================================================================

# People: ", Jr." / ", Sr." / ", II" / ", III" / ", IV"
NAME_SUFFIX_PATTERN = re.compile(
    r",\s*(Jr\.?|Sr\.?|II|III|IV)(?=\s*,|\s*$)"
)

# Companies: ", Inc." / ", Ltd." / ", LLC" / ...
COMPANY_SUFFIX_PATTERN = re.compile(
    r",\s*("
    r"Inc\.?|Ltd\.?|LLC|L\.L\.C\.|S\.A\.|S\.L\.|S\.r\.l\.|Co\.|Corp\.|GmbH"
    r"|Pvt\.? Ltd\.?|PLC|AG|AB|AS|SA"
    r")(?=\s*,|\s*$)"
)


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


# =============================================================================
# LIST AND COLUMN HELPERS
# =============================================================================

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


def count_changed_rows(before, after):
    """How many values differ between two versions of a column."""

    changed = before.fillna("") != after.fillna("")

    return int(changed.sum())


# =============================================================================
# 0/1 ENCODING
# Turns a column of lists into one 0/1 column per value.
# =============================================================================

def multi_hot(lists, prefix, top_n=None, add_other=False, add_unknown=False):
    """
    One 0/1 column per value in `lists`.

    lists        a column where each row is a list, e.g. ['Drama', 'Comedy']
    prefix       the start of each new column name, e.g. "genre" -> genre_drama
    top_n        keep only the N most common values (None = keep all)
    add_other    add <prefix>_other: 1 if the row has a value outside the top N
    add_unknown  add <prefix>_unknown: 1 if the row's list is empty

    Returns the new columns and the list of values that got their own column.
    """

    # Count how often each value appears, most common first.
    value_counts = lists.explode().dropna().value_counts()

    if top_n is None:
        kept_values = list(value_counts.index)
    else:
        kept_values = list(value_counts.index[:top_n])

    kept_set = set(kept_values)

    new_columns = {}

    # One column per kept value.
    for value in kept_values:
        column_name = f"{prefix}_{slug(value)}"

        def has_value(items, value=value):
            return int(value in items)

        new_columns[column_name] = lists.apply(has_value)

    # Any value outside the kept list.
    if add_other:

        def has_other_value(items):
            return int(any(item not in kept_set for item in items))

        new_columns[f"{prefix}_other"] = lists.apply(has_other_value)

    # Empty list (the field was blank).
    if add_unknown:

        def is_empty(items):
            return int(len(items) == 0)

        new_columns[f"{prefix}_unknown"] = lists.apply(is_empty)

    encoded = pd.DataFrame(new_columns, index=lists.index)

    return encoded, kept_values


# =============================================================================
# TRACK RECORDS
# =============================================================================

def track_record(df, column, global_mean):
    """
    Track-record features for one column (cast, directors or production_companies).

    For every name on a movie, average the ratings of that name's films released
    in EARLIER months, then summarize all the names on the movie.

    Returns four columns: <column>_track_mean, _track_best, _prior_films, _count.
    """

    # --- 1. One row per (movie, name) pair -----------------------------------
    name_lists = unique_list(df[column])
    names_per_movie = name_lists.str.len()

    # Months counted from year 0, so "earlier" is a simple comparison.
    release_period = (df["release_year"] * 12 + df["release_month"]).to_numpy()
    ratings = df[TARGET].to_numpy()

    movie_row = np.repeat(np.arange(len(df)), names_per_movie)

    if len(movie_row):
        all_names = np.concatenate(name_lists.to_numpy())
    else:
        all_names = []

    pairs = pd.DataFrame({
        "row": movie_row,
        "name": all_names,
        "period": release_period[movie_row],
        "rating": ratings[movie_row],
    })

    # --- 2. Each name's running totals, counting EARLIER months only --------
    by_month = (
        pairs
        .groupby(["name", "period"])["rating"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values(["name", "period"])
    )

    running_sum = by_month.groupby("name")["sum"].cumsum()
    running_count = by_month.groupby("name")["count"].cumsum()

    # Subtracting this month's films leaves only the earlier months.
    by_month["prior_sum"] = running_sum - by_month["sum"]
    by_month["prior_count"] = running_count - by_month["count"]

    pairs = pairs.merge(
        by_month[["name", "period", "prior_sum", "prior_count"]],
        on=["name", "period"],
        how="left",
    )

    # --- 3. Track record, pulled toward the overall average ------------------
    shrink = TRACK_RECORD_SHRINK

    pairs["track"] = (
        (pairs["prior_sum"] + shrink * global_mean)
        / (pairs["prior_count"] + shrink)
    )

    # No earlier films = no track record.
    pairs.loc[pairs["prior_count"] == 0, "track"] = np.nan

    # --- 4. Summarize all the names on each movie ---------------------------
    stats = (
        pairs
        .groupby("row")
        .agg(
            track_mean=("track", "mean"),
            track_best=("track", "max"),
            prior_films=("prior_count", "sum"),
            count=("name", "size"),
        )
        .reindex(range(len(df)))
    )

    # Movies with nobody listed: 0 earlier films, 0 names.
    stats["prior_films"] = stats["prior_films"].fillna(0).astype(int)
    stats["count"] = stats["count"].fillna(0).astype(int)

    stats.columns = [f"{column}_{name}" for name in stats.columns]
    stats.index = df.index

    return stats


# =============================================================================
# OVERVIEW TEXT SCORE
# =============================================================================

def make_overview_model():
    """A fresh TF-IDF vectorizer and ridge regression with the settings above."""

    vectorizer = TfidfVectorizer(
        max_features=OVERVIEW_MAX_FEATURES,
        ngram_range=OVERVIEW_NGRAM_RANGE,
        min_df=OVERVIEW_MIN_DOCUMENTS,
        sublinear_tf=True,
    )

    model = Ridge(alpha=OVERVIEW_RIDGE_ALPHA)

    return vectorizer, model


def overview_scores(train, test):
    """
    Predicted rating from the overview text.

    Train: out-of-fold. Train is split into OVERVIEW_FOLDS groups, and each
           group is scored by a model trained on the other groups.
    Test:  scored by a model trained on all of train.
    """

    train_text = train["overview"].fillna("")
    test_text = test["overview"].fillna("")
    train_ratings = train[TARGET].to_numpy()

    # --- Train: out-of-fold scores -------------------------------------------
    train_scores = np.zeros(len(train))

    folds = KFold(
        OVERVIEW_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    for fit_rows, score_rows in folds.split(train_text):

        vectorizer, model = make_overview_model()

        fit_words = vectorizer.fit_transform(train_text.iloc[fit_rows])
        model.fit(fit_words, train_ratings[fit_rows])

        score_words = vectorizer.transform(train_text.iloc[score_rows])
        train_scores[score_rows] = model.predict(score_words)

    # --- Test: one model trained on all of train -----------------------------
    vectorizer, model = make_overview_model()

    all_train_words = vectorizer.fit_transform(train_text)
    model.fit(all_train_words, train_ratings)

    test_words = vectorizer.transform(test_text)
    test_scores = model.predict(test_words)

    return train_scores, test_scores


# =============================================================================
# PREPROCESSING STEPS
# Each step takes the data and the log, and returns the updated data.
# =============================================================================

# ----- Cleaning --------------------------------------------------------------

def step_1_clean_budget(df, log):
    """Budget of 0 means unknown: set it to missing and add a budget_known flag."""

    budget_is_known = df["budget"] > 0

    df["budget_known"] = budget_is_known.astype(int)
    df["budget"] = df["budget"].where(budget_is_known, np.nan)

    zeros_replaced = int((df["budget_known"] == 0).sum())
    budgets_known = int(df["budget_known"].sum())
    small_budgets = int((df["budget"] < 1000).sum())

    log.append(
        f"budget: {zeros_replaced:,} zeros set to missing; "
        f"{budgets_known:,} known (kept {small_budgets:,} under $1,000)"
    )

    return df


def step_2_drop_revenue(df, log):
    """Revenue is only known after release, so it can't be used."""

    df = df.drop(columns=["revenue"])

    log.append("revenue: column dropped")

    return df


def step_3_keep_runtime(df, log):
    """Runtime is left as it is (including very long films like Cinématon)."""

    shortest = df["runtime"].min()
    longest = df["runtime"].max()

    log.append(f"runtime: unchanged (range {shortest}-{longest} min)")

    return df


def step_4_repair_garbled_text(df, log):
    """Repair mis-encoded characters in every text column."""

    for column in TEXT_COLUMNS:

        before = df[column].copy()
        df[column] = df[column].apply(repair_text)

        changed = count_changed_rows(before, df[column])

        if changed:
            log.append(f"garbled text: repaired {changed:,} rows in {column}")

    return df


def step_5_rejoin_suffixes(df, log):
    """Rejoin suffixes that the comma-separated lists split off."""

    # People's names
    for column in NAME_COLUMNS:

        before = df[column].copy()
        df[column] = df[column].apply(join_name_suffixes)

        changed = count_changed_rows(before, df[column])

        if changed:
            log.append(f"name suffixes: rejoined in {changed:,} rows of {column}")

    # Company names
    before = df["production_companies"].copy()
    df["production_companies"] = df["production_companies"].apply(join_company_suffixes)

    changed = count_changed_rows(before, df["production_companies"])

    if changed:
        log.append(
            f"company suffixes (Ltd., Inc., ...): rejoined in {changed:,} rows "
            "of production_companies"
        )

    return df


# ----- Encoding --------------------------------------------------------------

def step_6_split_release_date(df, log):
    """release_date -> release_year and release_month (in the same position)."""

    dates = pd.to_datetime(df["release_date"], format="mixed", errors="coerce")

    unreadable_dates = int(dates.isna().sum())

    if unreadable_dates:
        raise ValueError(f"{unreadable_dates} release dates could not be parsed")

    position = df.columns.get_loc("release_date")
    df.insert(position, "release_year", dates.dt.year.astype(int))

    position = df.columns.get_loc("release_date")
    df.insert(position, "release_month", dates.dt.month.astype(int))

    df = df.drop(columns=["release_date"])

    first_year = df["release_year"].min()
    last_year = df["release_year"].max()

    log.append(
        f"release_date -> release_year ({first_year}-{last_year}) "
        "and release_month; release_date dropped"
    )

    return df


def step_7_encode_genres(df, log):
    """genres -> one 0/1 column per genre."""

    genre_lists = split_list(df["genres"])

    # Rows that list the same genre twice (each genre still counts once).
    def has_duplicate(items):
        return len(items) != len(set(items))

    duplicate_rows = int(genre_lists.apply(has_duplicate).sum())

    genre_columns, genres = multi_hot(genre_lists, "genre")

    log.append(f"genres -> {len(genres)} genre_* columns: {', '.join(genres)}")

    if duplicate_rows:
        log.append(f"genres: {duplicate_rows} rows listed a genre twice (counted once)")

    df = df.drop(columns=["genres"])
    df = pd.concat([df, genre_columns], axis=1)

    return df


def step_8_encode_original_language(df, log):
    """original_language -> 0/1 columns for the top languages, plus lang_other."""

    language = df["original_language"]

    top_languages = language.value_counts().index[:TOP_ORIGINAL_LANGUAGES]

    grouped_language = language.where(language.isin(top_languages), "other")

    language_columns = pd.get_dummies(grouped_language, prefix="lang", dtype=int)

    # Clean column names, then order them: most common language first, "other" last.
    language_columns.columns = [
        "lang_" + slug(name[len("lang_"):]) for name in language_columns.columns
    ]

    column_order = [f"lang_{slug(code)}" for code in top_languages] + ["lang_other"]
    language_columns = language_columns[column_order]

    other_rows = int(language_columns["lang_other"].sum())

    log.append(
        f"original_language -> top {TOP_ORIGINAL_LANGUAGES} + lang_other "
        f"({other_rows:,} rows in other)"
    )

    df = df.drop(columns=["original_language"])
    df = pd.concat([df, language_columns], axis=1)

    return df


def step_9_encode_countries_and_spoken_languages(df, log):
    """production_countries and spoken_languages -> top N + other + unknown."""

    # ----- Production countries -----
    country_columns, countries = multi_hot(
        split_list(df["production_countries"]),
        prefix="country",
        top_n=TOP_COUNTRIES,
        add_other=True,
        add_unknown=True,
    )

    country_other = int(country_columns["country_other"].sum())
    country_unknown = int(country_columns["country_unknown"].sum())

    log.append(
        f"production_countries -> top {TOP_COUNTRIES} + country_other "
        f"({country_other:,}) + country_unknown ({country_unknown:,})"
    )

    # ----- Spoken languages -----
    spoken_columns, spoken = multi_hot(
        split_list(df["spoken_languages"]),
        prefix="spoken",
        top_n=TOP_SPOKEN_LANGUAGES,
        add_other=True,
        add_unknown=True,
    )

    spoken_other = int(spoken_columns["spoken_other"].sum())
    spoken_unknown = int(spoken_columns["spoken_unknown"].sum())

    log.append(
        f"spoken_languages -> top {TOP_SPOKEN_LANGUAGES} + spoken_other "
        f"({spoken_other:,}) + spoken_unknown ({spoken_unknown:,})"
    )

    df = df.drop(columns=["production_countries", "spoken_languages"])
    df = pd.concat([df, country_columns, spoken_columns], axis=1)

    return df


# ----- Track records ---------------------------------------------------------

def step_10_add_track_records(df, log):
    """Track-record features for cast, directors and production companies."""

    is_train = df["release_year"] < TEST_FROM_YEAR

    # The "average film" that short track records are pulled toward.
    # Uses training years only.
    global_mean = df.loc[is_train, TARGET].mean()

    for column in TRACK_RECORD_COLUMNS:

        stats = track_record(df, column, global_mean)
        df = pd.concat([df, stats], axis=1)

        has_track_record = stats[f"{column}_track_mean"].notna()
        train_share = has_track_record[is_train].mean()
        test_share = has_track_record[~is_train].mean()

        log.append(
            f"{column} track record -> {', '.join(stats.columns)}; "
            f"movies with a track record: train {train_share:.0%}, test {test_share:.0%}"
        )

    return df


# ----- Split and overview ----------------------------------------------------

def step_11_split_train_test(df, log):
    """Train = released before TEST_FROM_YEAR; test = that year and later."""

    is_train = df["release_year"] < TEST_FROM_YEAR

    train = df[is_train].copy()
    test = df[~is_train].copy()

    log.append(
        f"split: train = released before {TEST_FROM_YEAR} ({len(train):,} rows), "
        f"test = {TEST_FROM_YEAR} and later ({len(test):,} rows)"
    )

    return train, test


def step_12_add_overview_features(train, test, log):
    """overview -> overview_score (text model prediction) and overview_length."""

    train_scores, test_scores = overview_scores(train, test)

    train["overview_score"] = train_scores
    test["overview_score"] = test_scores

    train["overview_length"] = train["overview"].fillna("").str.len()
    test["overview_length"] = test["overview"].fillna("").str.len()

    log.append(
        f"overview -> overview_score (TF-IDF + ridge, {OVERVIEW_FOLDS}-fold "
        "out-of-fold on train) and overview_length"
    )

    return train, test


# ----- Finishing -------------------------------------------------------------

def step_13_finish(train, test, log):
    """Drop the raw text columns and list the model's feature columns."""

    train = train.drop(columns=DROP_TEXT_COLUMNS)
    test = test.drop(columns=DROP_TEXT_COLUMNS)

    log.append(f"dropped text columns: {', '.join(DROP_TEXT_COLUMNS)}")

    features = [column for column in train.columns if column not in NOT_FEATURES]

    log.append(
        f"End: train {train.shape[0]:,} x {train.shape[1]}, "
        f"test {test.shape[0]:,} x {test.shape[1]}; "
        f"{len(features)} feature columns (listed in feature_columns.txt)"
    )

    return train, test, features


# =============================================================================
# RUN ALL STEPS
# =============================================================================

def preprocess(df):
    """Run every step in order. Returns train, test, feature list and log."""

    log = []
    df = df.copy()

    log.append(f"Start: {len(df):,} rows x {df.shape[1]} columns")

    # Cleaning
    df = step_1_clean_budget(df, log)
    df = step_2_drop_revenue(df, log)
    df = step_3_keep_runtime(df, log)
    df = step_4_repair_garbled_text(df, log)
    df = step_5_rejoin_suffixes(df, log)

    # Encoding
    df = step_6_split_release_date(df, log)
    df = step_7_encode_genres(df, log)
    df = step_8_encode_original_language(df, log)
    df = step_9_encode_countries_and_spoken_languages(df, log)

    # Track records
    df = step_10_add_track_records(df, log)

    # Split and overview
    train, test = step_11_split_train_test(df, log)
    train, test = step_12_add_overview_features(train, test, log)

    # Finishing
    train, test, features = step_13_finish(train, test, log)

    return train, test, features, log


def save_outputs(train, test, features, log, output_folder):
    """Write the train/test files, the feature list and the log."""

    os.makedirs(output_folder, exist_ok=True)

    train.to_csv(os.path.join(output_folder, "train.csv"), index=False)
    test.to_csv(os.path.join(output_folder, "test.csv"), index=False)

    with open(os.path.join(output_folder, "feature_columns.txt"), "w") as file:
        file.write("\n".join(features) + "\n")

    with open(os.path.join(output_folder, "preprocessing_log.txt"), "w") as file:
        file.write("\n".join(log) + "\n")


if __name__ == "__main__":

    if len(sys.argv) != 3:
        sys.exit("Usage: python preprocess_movies.py input.csv output_folder")

    input_file = sys.argv[1]
    output_folder = sys.argv[2]

    raw = pd.read_csv(input_file)

    train, test, features, log = preprocess(raw)

    save_outputs(train, test, features, log, output_folder)

    print("\n".join(log))
    print(
        "Saved train.csv, test.csv, feature_columns.txt and preprocessing_log.txt "
        f"to {output_folder}"
    )
