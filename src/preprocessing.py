"""Build train/test objects and dataset diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_loader import GoodreadsData

# `surprise` is imported lazily so EDA-only pages still work without it.


@dataclass
class SplitData:
    """Bundle of train/test objects used by the modeling code."""
    trainset: object
    testset: list
    data: object
    reader: object
    rating_scale: tuple


def build_surprise_split(
    data: GoodreadsData,
    test_size: float = 0.2,
    random_state: int = 1738,
) -> SplitData:
    """Wrap ratings in a `surprise` dataset and create a hold-out split."""
    from surprise import Dataset, Reader
    from surprise.model_selection import train_test_split

    reader = Reader(rating_scale=data.rating_scale)
    surprise_data = Dataset.load_from_df(
        data.ratings[["user_id", "book_id", "rating"]], reader
    )
    trainset, testset = train_test_split(
        surprise_data, test_size=test_size, random_state=random_state
    )
    return SplitData(
        trainset=trainset,
        testset=testset,
        data=surprise_data,
        reader=reader,
        rating_scale=data.rating_scale,
    )


def build_full_trainset(data: GoodreadsData):
    """Build a `surprise` trainset from all ratings."""
    from surprise import Dataset, Reader

    reader = Reader(rating_scale=data.rating_scale)
    surprise_data = Dataset.load_from_df(
        data.ratings[["user_id", "book_id", "rating"]], reader
    )
    return surprise_data.build_full_trainset()


def notebook_modeling_data(
    data: GoodreadsData,
    min_book_ratings: int = 5,
) -> GoodreadsData:
    """Apply the final notebook's cleaning step for model comparison."""
    common_books = set(data.books["book_id"]).intersection(data.ratings["book_id"])
    ratings_common = data.ratings[data.ratings["book_id"].isin(common_books)].copy()

    book_rating_counts = ratings_common.groupby("book_id")["rating"].count()
    valid_books = set(book_rating_counts[book_rating_counts >= min_book_ratings].index)

    ratings_clean = ratings_common[ratings_common["book_id"].isin(valid_books)].copy()
    books_clean = data.books[data.books["book_id"].isin(valid_books)].copy()
    scale = (float(ratings_clean["rating"].min()), float(ratings_clean["rating"].max()))

    return GoodreadsData(
        ratings=ratings_clean.reset_index(drop=True),
        books=books_clean.reset_index(drop=True),
        rating_scale=scale,
        meta_columns=data.meta_columns.copy(),
    )


@dataclass
class Diagnostics:
    sparsity: float
    n_cold_users: int
    n_cold_books: int
    pct_cold_users: float
    pct_cold_books: float
    cold_threshold: int
    popularity_gini: float
    top1pct_rating_share: float
    long_tail_share: float


def compute_diagnostics(data: GoodreadsData, cold_threshold: int = 5) -> Diagnostics:
    """Quantify the three classic CF failure modes: sparsity, cold start, popularity bias."""
    rpu = data.ratings.groupby("user_id").size()
    rpb = data.ratings.groupby("book_id").size()

    n_cold_users = int((rpu < cold_threshold).sum())
    n_cold_books = int((rpb < cold_threshold).sum())

    gini = _gini(rpb.values)
    top_k = max(1, int(0.01 * len(rpb)))
    top1pct_share = rpb.sort_values(ascending=False).head(top_k).sum() / rpb.sum()

    return Diagnostics(
        sparsity=data.sparsity,
        n_cold_users=n_cold_users,
        n_cold_books=n_cold_books,
        pct_cold_users=n_cold_users / max(1, len(rpu)),
        pct_cold_books=n_cold_books / max(1, len(rpb)),
        cold_threshold=cold_threshold,
        popularity_gini=gini,
        top1pct_rating_share=float(top1pct_share),
        long_tail_share=n_cold_books / max(1, len(rpb)),
    )


def _gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient of a non-negative array."""
    if len(values) == 0:
        return 0.0
    sorted_vals = np.sort(values.astype(float))
    n = len(sorted_vals)
    cum = np.cumsum(sorted_vals)
    if cum[-1] == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_vals)) / (n * cum[-1]) - (n + 1) / n)
