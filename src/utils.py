"""Small shared helpers used across the project."""

from __future__ import annotations

import os
from typing import Iterable, Optional

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "user_id":        ["user_id", "user", "reviewerid", "userid", "reviewer_id"],
    "book_id":        ["book_id", "item_id", "book", "itemid", "bookid", "isbn13", "work_id"],
    "rating":         ["rating", "stars", "score", "rating_value"],
    "title":          ["title", "book_title", "original_title", "name"],
    "author":         ["author", "authors", "author_name", "by"],
    "average_rating": ["average_rating", "avg_rating", "mean_rating"],
    "ratings_count":  ["ratings_count", "num_ratings", "rating_count", "n_ratings", "work_ratings_count"],
    "genre":          ["genre", "genres", "shelves", "shelf", "tags"],
    "year":           ["original_publication_year", "publication_year", "year", "pub_year"],
    "image_url":      ["image_url", "img_url", "cover_url", "small_image_url"],
    "isbn":           ["isbn", "isbn10", "isbn13"],
}


def _normalize(name: str) -> str:
    """Lower-case and strip punctuation so 'Reviewer ID' == 'reviewerid'."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def detect_columns(df: pd.DataFrame, wanted: Iterable[str]) -> dict:
    """
    Map our canonical field names -> the actual column names in `df`.

    Returns a dict like {"user_id": "reviewerID", "rating": "stars", ...}.
    Only includes fields that were actually found. Callers decide which ones
    are *required* and raise their own clear errors if a required one is missing.
    """
    normalized_lookup = {_normalize(c): c for c in df.columns}
    found = {}
    for canonical in wanted:
        for alias in COLUMN_ALIASES.get(canonical, [canonical]):
            actual = normalized_lookup.get(_normalize(alias))
            if actual is not None:
                found[canonical] = actual
                break
    return found


def matrix_sparsity(n_ratings: int, n_users: int, n_items: int) -> float:
    """Return the empty share of the user-item matrix."""
    possible = n_users * n_items
    if possible == 0:
        return 0.0
    return 1.0 - (n_ratings / possible)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide without blowing up on zero denominators (used in metric helpers)."""
    return numerator / denominator if denominator else default


def get_api_key(env_var: str = "GEMINI_API_KEY") -> Optional[str]:
    """Read an API key from the environment or Streamlit secrets."""
    key = os.environ.get(env_var)
    if key:
        return key.strip()

    # Import lazily so non-UI code does not require Streamlit.
    try:
        import streamlit as st

        if hasattr(st, "secrets") and env_var in st.secrets:
            return str(st.secrets[env_var]).strip()
    except Exception:
        pass
    return None


def truncate(text: str, max_len: int = 60) -> str:
    """Trim long titles for tidy display in tables/cards."""
    text = str(text)
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def pct(x: float, digits: int = 1) -> str:
    """Format a 0-1 fraction as a percentage string."""
    return f"{100 * x:.{digits}f}%"
