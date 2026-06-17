"""Save user ratings and merge them back into the working dataset."""

from __future__ import annotations

import os
from dataclasses import replace

import pandas as pd

from .data_loader import GoodreadsData, DEFAULT_DATA_DIR

_OUTPUTS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "outputs")
USER_RATINGS_PATH = os.path.join(_OUTPUTS_DIR, "user_ratings.csv")
DISMISSED_PATH = os.path.join(_OUTPUTS_DIR, "user_dismissed.csv")

APP_READER_ID = "me"

_STORE_COLS = ["user_id", "book_id", "rating"]
_DISMISS_COLS = ["user_id", "book_id"]


def load_user_ratings(path: str = USER_RATINGS_PATH) -> pd.DataFrame:
    """Return the saved user-ratings table (empty, typed frame if none yet)."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=_STORE_COLS)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=_STORE_COLS)
    for c in _STORE_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[_STORE_COLS].copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return df.dropna(subset=["book_id", "rating"]).reset_index(drop=True)


def save_rating(book_id, rating: float, user_id: str = APP_READER_ID,
                path: str = USER_RATINGS_PATH) -> pd.DataFrame:
    """Save one rating, replacing any earlier rating for the same book."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store = load_user_ratings(path)
    mask = ~((store["user_id"].astype(str) == str(user_id)) &
             (store["book_id"].astype(str) == str(book_id)))
    store = store[mask]
    new_row = pd.DataFrame([{"user_id": user_id, "book_id": book_id,
                             "rating": float(rating)}])
    store = new_row if store.empty else pd.concat([store, new_row], ignore_index=True)
    store.to_csv(path, index=False)
    return store


def remove_rating(book_id, user_id: str = APP_READER_ID,
                  path: str = USER_RATINGS_PATH) -> pd.DataFrame:
    """Delete the reader's rating for a book (used by an 'undo' control)."""
    store = load_user_ratings(path)
    mask = ~((store["user_id"].astype(str) == str(user_id)) &
             (store["book_id"].astype(str) == str(book_id)))
    store = store[mask]
    store.to_csv(path, index=False)
    return store


def get_reader_rating(book_id, user_id: str = APP_READER_ID,
                      path: str = USER_RATINGS_PATH):
    """Return the reader's saved rating for a book, or None."""
    store = load_user_ratings(path)
    hit = store[(store["user_id"].astype(str) == str(user_id)) &
                (store["book_id"].astype(str) == str(book_id))]
    return float(hit["rating"].iloc[0]) if len(hit) else None


def n_saved_ratings(path: str = USER_RATINGS_PATH) -> int:
    """How many reader-supplied ratings are currently stored."""
    return len(load_user_ratings(path))


def merge_into_data(data: GoodreadsData,
                    path: str = USER_RATINGS_PATH) -> GoodreadsData:
    """Return a new `GoodreadsData` object with saved ratings added in."""
    saved = load_user_ratings(path)
    if saved.empty:
        return data

    known_books = set(data.books["book_id"])
    saved = saved[saved["book_id"].isin(known_books)]
    if saved.empty:
        return data

    base = data.ratings
    keys_existing = set(zip(base["user_id"].astype(str), base["book_id"].astype(str)))
    saved_keys = set(zip(saved["user_id"].astype(str), saved["book_id"].astype(str)))
    overlap = keys_existing & saved_keys
    if overlap:
        keep = ~base.apply(
            lambda r: (str(r["user_id"]), str(r["book_id"])) in overlap, axis=1)
        base = base[keep]

    merged = pd.concat([base, saved[_STORE_COLS]], ignore_index=True)
    merged["rating"] = pd.to_numeric(merged["rating"], errors="coerce")
    merged = merged.dropna(subset=["rating"]).reset_index(drop=True)

    return replace(data, ratings=merged)


# ---------------------------------------------------------------------------
# "Not interested" / hidden books
# ---------------------------------------------------------------------------
def load_dismissed(path: str = DISMISSED_PATH) -> pd.DataFrame:
    """Return the saved 'not interested' table (empty, typed frame if none yet)."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=_DISMISS_COLS)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=_DISMISS_COLS)
    for c in _DISMISS_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[_DISMISS_COLS].dropna(subset=["book_id"]).reset_index(drop=True)


def dismiss_book(book_id, user_id: str = APP_READER_ID,
                 path: str = DISMISSED_PATH) -> pd.DataFrame:
    """Mark a book as 'not interested' so it is hidden from future picks."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store = load_dismissed(path)
    mask = ~((store["user_id"].astype(str) == str(user_id)) &
             (store["book_id"].astype(str) == str(book_id)))
    store = store[mask]
    new_row = pd.DataFrame([{"user_id": user_id, "book_id": book_id}])
    store = new_row if store.empty else pd.concat([store, new_row], ignore_index=True)
    store.to_csv(path, index=False)
    return store


def undismiss_book(book_id, user_id: str = APP_READER_ID,
                   path: str = DISMISSED_PATH) -> pd.DataFrame:
    """Un-hide a previously dismissed book."""
    store = load_dismissed(path)
    mask = ~((store["user_id"].astype(str) == str(user_id)) &
             (store["book_id"].astype(str) == str(book_id)))
    store = store[mask]
    store.to_csv(path, index=False)
    return store


def dismissed_ids(user_id: str = APP_READER_ID, path: str = DISMISSED_PATH) -> set:
    """Return the set of book_ids the reader has marked 'not interested'."""
    store = load_dismissed(path)
    hits = store[store["user_id"].astype(str) == str(user_id)]
    return set(hits["book_id"])
