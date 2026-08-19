"""
data_prep.py  —  Stage 1: Data Preparation for MovieIQ
=======================================================

Single source of truth for loading and cleaning the movie dataset. Every other
part of the project (EDA, statistical tests, the model, and the Streamlit app)
imports from here, so the data is prepared exactly once and identically
everywhere.

What this module does:
  * loads movies.csv
  * drops rows with missing / non-positive budget or revenue
  * builds the binary target  success = 1 if revenue > budget else 0
  * parses the multi-genre `genres` text column into usable structures
      - genre_list     : list[str] of genre names
      - primary_genre  : the first listed genre ("Unknown" if none)
      - n_genres       : how many genres the film is tagged with
  * can multi-hot encode genres (one 0/1 column per genre) for modelling
"""
from __future__ import annotations

import ast
import os

import pandas as pd

# Resolve the dataset path relative to THIS file, so the code works no matter
# what the current working directory is — locally or on Streamlit Cloud.
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "movies.csv")

# The five numeric performance indicators the brief cares about.
NUMERIC_COLS = ["budget", "revenue", "popularity", "runtime", "vote_average"]


def parse_genres(raw) -> list[str]:
    """Convert one raw `genres` cell into a clean list of genre names.

    The column stores a *string* that looks like a Python list of dicts, e.g.
        "[{'id': 18, 'name': 'Drama'}]"  ->  ["Drama"]
    We evaluate it safely with ast.literal_eval (never eval) and pull out each
    'name'. Empty ("[]"), missing, or malformed cells return an empty list.
    """
    if isinstance(raw, list):            # already parsed
        items = raw
    elif not isinstance(raw, str) or raw.strip() in ("", "[]", "nan", "NaN", "None"):
        return []
    else:
        try:
            items = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
    names: list[str] = []
    for it in items:
        if isinstance(it, dict) and "name" in it:
            names.append(str(it["name"]).strip())
        elif isinstance(it, str):
            names.append(it.strip())
    return names


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV straight from disk with no transformations."""
    return pd.read_csv(path)


def clean_invalid(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows with missing or non-positive budget/revenue.

    A budget or revenue of 0 (or negative, or blank) is almost never a real
    figure — it means the value was *unreported*. Keeping it would corrupt the
    success label (a film with revenue 0 is auto-labelled a failure) and break
    any ratio-based analysis, so we drop those rows. We return a small stats
    dict so the report can show exactly what was removed.
    """
    n_start = len(df)
    diagnostics = {
        "rows_start": n_start,
        "budget_missing": int(df["budget"].isna().sum()),
        "revenue_missing": int(df["revenue"].isna().sum()),
        "budget_zero_or_neg": int((df["budget"] <= 0).sum()),
        "revenue_zero_or_neg": int((df["revenue"] <= 0).sum()),
    }
    mask = (df["budget"] > 0) & (df["revenue"] > 0)
    clean = df[mask].copy()
    diagnostics["rows_removed"] = n_start - len(clean)
    diagnostics["rows_kept"] = len(clean)
    return clean, diagnostics


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the binary target column: success = 1 if revenue > budget else 0."""
    df = df.copy()
    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    return df


def add_genre_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add genre_list, primary_genre and n_genres derived from `genres`."""
    df = df.copy()
    df["genre_list"] = df["genres"].apply(parse_genres)
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df["n_genres"] = df["genre_list"].apply(len)
    return df


def all_genres(df: pd.DataFrame) -> list[str]:
    """Sorted list of every distinct genre present in the data."""
    return sorted({g for lst in df["genre_list"] for g in lst})


def genre_dummies(df: pd.DataFrame, prefix: str = "genre") -> pd.DataFrame:
    """Multi-hot encode genres: one 0/1 column per genre name.

    A film tagged with two genres gets a 1 in both columns; a film with no
    genre listed is all-zeros (which cleanly represents "genre unknown").
    """
    genres = all_genres(df)
    data = {f"{prefix}_{g}": df["genre_list"].apply(lambda lst, g=g: int(g in lst))
            for g in genres}
    return pd.DataFrame(data, index=df.index)


def load_prepared(path: str = DATA_PATH, drop_invalid: bool = True) -> pd.DataFrame:
    """One-call pipeline: load -> clean -> add target -> add genre features.

    This is the function the rest of the project calls.
    """
    df = load_raw(path)
    if drop_invalid:
        df, _ = clean_invalid(df)
    df = add_target(df)
    df = add_genre_features(df)
    return df


if __name__ == "__main__":
    # Quick smoke test when run directly.
    d = load_prepared()
    print(d.shape)
    print(d[["title", "budget", "revenue", "success", "primary_genre", "genre_list"]].head())
