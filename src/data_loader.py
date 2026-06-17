"""Load Goodreads ratings and book metadata into a consistent schema."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .utils import detect_columns, matrix_sparsity

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

RATING_COLS = ["user_id", "book_id", "rating"]
BOOK_META_COLS = ["book_id", "title", "author", "average_rating",
                  "ratings_count", "genre", "year", "image_url"]


class DataLoadError(Exception):
    """Raised when the ratings or books files cannot be loaded cleanly."""


@dataclass
class GoodreadsData:
    """Cleaned ratings and books tables plus a few summary properties."""

    ratings: pd.DataFrame
    books: pd.DataFrame
    rating_scale: tuple = (1.0, 5.0)
    meta_columns: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return self.ratings["user_id"].nunique()

    @property
    def n_books(self) -> int:
        return self.ratings["book_id"].nunique()

    @property
    def n_ratings(self) -> int:
        return len(self.ratings)

    @property
    def avg_rating(self) -> float:
        return float(self.ratings["rating"].mean())

    @property
    def sparsity(self) -> float:
        return matrix_sparsity(self.n_ratings, self.n_users, self.n_books)

    def title_lookup(self) -> dict:
        """Return a `book_id -> title` lookup."""
        return dict(zip(self.books["book_id"], self.books["title"]))

    def book_row(self, book_id) -> Optional[pd.Series]:
        """Return the metadata row for one book (or None)."""
        match = self.books[self.books["book_id"] == book_id]
        return match.iloc[0] if len(match) else None


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def _find_file(data_dir: str, keywords: list[str]) -> Optional[str]:
    """Find a CSV whose filename contains one of the given keywords."""
    candidates = glob.glob(os.path.join(data_dir, "*.csv"))
    for kw in keywords:
        for path in candidates:
            if kw in os.path.basename(path).lower():
                return path
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def load_goodreads(
    data_dir: str = DEFAULT_DATA_DIR,
    ratings_path: Optional[str] = None,
    books_path: Optional[str] = None,
    sample_n_ratings: Optional[int] = None,
    random_state: int = 6604,
) -> GoodreadsData:
    """Load ratings and books, then normalize the columns."""
    if ratings_path is None:
        ratings_path = _find_file(data_dir, ["rating"])
    if books_path is None:
        books_path = _find_file(data_dir, ["book"])

    if not ratings_path or not os.path.exists(ratings_path):
        raise DataLoadError(
            f"Could not find a ratings CSV in '{data_dir}'. Place a file whose "
            f"name contains 'rating' there (columns: user, book, rating)."
        )

    ratings_raw = pd.read_csv(ratings_path)
    books_raw = pd.read_csv(books_path) if books_path and os.path.exists(books_path) else pd.DataFrame()

    ratings = _normalize_ratings(ratings_raw)
    books, meta_columns = _normalize_books(books_raw, ratings)

    # Sample by user so each retained user keeps a full rating history.
    if sample_n_ratings is not None and len(ratings) > sample_n_ratings:
        ratings = _subsample_by_users(ratings, sample_n_ratings, random_state)
        books = books[books["book_id"].isin(ratings["book_id"].unique())].copy()

    scale = (float(ratings["rating"].min()), float(ratings["rating"].max()))
    return GoodreadsData(ratings=ratings, books=books, rating_scale=scale,
                         meta_columns=meta_columns)


def _normalize_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Detect the required rating columns and standardize their names."""
    cols = detect_columns(df, RATING_COLS)
    missing = [c for c in RATING_COLS if c not in cols]
    if missing:
        raise DataLoadError(
            "Ratings file is missing required column(s): "
            f"{missing}. Detected columns: {list(df.columns)}. "
            "Expected something like user_id / book_id / rating "
            "(aliases such as reviewerID, item_id, stars are accepted)."
        )

    out = df[[cols["user_id"], cols["book_id"], cols["rating"]]].copy()
    out.columns = ["user_id", "book_id", "rating"]
    out = out.dropna(subset=["user_id", "book_id", "rating"])
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out = out.dropna(subset=["rating"])
    return out.reset_index(drop=True)


def _normalize_books(books_df: pd.DataFrame, ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalize book metadata or build a minimal catalog if metadata is missing."""
    if books_df.empty:
        ids = sorted(ratings["book_id"].unique())
        synthetic = pd.DataFrame({"book_id": ids, "title": [f"Book {i}" for i in ids]})
        return synthetic, {}

    cols = detect_columns(books_df, BOOK_META_COLS)
    if "book_id" not in cols:
        # No way to join metadata -> degrade gracefully to synthetic titles.
        ids = sorted(ratings["book_id"].unique())
        synthetic = pd.DataFrame({"book_id": ids, "title": [f"Book {i}" for i in ids]})
        return synthetic, {}

    rename = {actual: canonical for canonical, actual in cols.items()}
    out = books_df.rename(columns=rename)[list(cols.keys())].copy()

    if "title" not in out.columns:
        out["title"] = out["book_id"].apply(lambda i: f"Book {i}")

    meta_columns = {c: (c in out.columns) for c in BOOK_META_COLS}
    return out.reset_index(drop=True), meta_columns


def _subsample_by_users(ratings: pd.DataFrame, target_rows: int, random_state: int) -> pd.DataFrame:
    """Subsample toward the denser core of the matrix."""
    per_book = ratings.groupby("book_id").size().sort_values(ascending=False)
    per_user = ratings.groupby("user_id").size().sort_values(ascending=False)

    n_books_keep = max(200, min(len(per_book), target_rows // 25))
    keep_books = set(per_book.head(n_books_keep).index)

    sub = ratings[ratings["book_id"].isin(keep_books)]
    per_user_sub = sub.groupby("user_id").size().sort_values(ascending=False)

    kept_users, running = [], 0
    for uid, cnt in per_user_sub.items():
        kept_users.append(uid)
        running += int(cnt)
        if running >= target_rows:
            break

    out = sub[sub["user_id"].isin(kept_users)].reset_index(drop=True)
    return out
