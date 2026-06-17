"""EDA tables and short written insights for the app."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_loader import GoodreadsData
from .utils import pct


# ---------------------------------------------------------------------------
# Core distributions
# ---------------------------------------------------------------------------
def rating_distribution(data: GoodreadsData) -> pd.DataFrame:
    """Count of ratings at each star value (for a histogram/bar chart)."""
    dist = data.ratings["rating"].value_counts().sort_index()
    return dist.rename_axis("rating").reset_index(name="count")


def ratings_per_user(data: GoodreadsData) -> pd.Series:
    """Count ratings per user."""
    return data.ratings.groupby("user_id").size()


def ratings_per_book(data: GoodreadsData) -> pd.Series:
    """Count ratings per book."""
    return data.ratings.groupby("book_id").size()


def top_most_rated_books(data: GoodreadsData, n: int = 20) -> pd.DataFrame:
    """Return the most-rated books."""
    counts = data.ratings.groupby("book_id").agg(
        n_ratings=("rating", "size"),
        mean_rating=("rating", "mean"),
    ).reset_index()
    counts = counts.merge(data.books, on="book_id", how="left")
    return counts.sort_values("n_ratings", ascending=False).head(n)


def top_highest_rated_books(data: GoodreadsData, n: int = 20, min_ratings: int = 50) -> pd.DataFrame:
    """Return highest-rated books after applying a minimum-vote threshold."""
    agg = data.ratings.groupby("book_id").agg(
        n_ratings=("rating", "size"),
        mean_rating=("rating", "mean"),
    ).reset_index()
    eligible = agg[agg["n_ratings"] >= min_ratings]
    eligible = eligible.merge(data.books, on="book_id", how="left")
    return eligible.sort_values("mean_rating", ascending=False).head(n)


@dataclass
class DatasetSummary:
    n_users: int
    n_books: int
    n_ratings: int
    avg_rating: float
    sparsity: float
    median_ratings_per_user: float
    median_ratings_per_book: float
    rating_scale: tuple


def summarize(data: GoodreadsData) -> DatasetSummary:
    rpu = ratings_per_user(data)
    rpb = ratings_per_book(data)
    return DatasetSummary(
        n_users=data.n_users,
        n_books=data.n_books,
        n_ratings=data.n_ratings,
        avg_rating=data.avg_rating,
        sparsity=data.sparsity,
        median_ratings_per_user=float(rpu.median()),
        median_ratings_per_book=float(rpb.median()),
        rating_scale=data.rating_scale,
    )


def insight_rating_distribution(data: GoodreadsData) -> list[str]:
    dist = data.ratings["rating"]
    mean = dist.mean()
    share_high = (dist >= 4).mean()
    mode_val = dist.mode().iloc[0]
    notes = [
        f"**Ratings skew positive:** the mean is {mean:.2f} and {pct(share_high)} of "
        f"all ratings are 4 stars or higher (mode = {mode_val:g}).",
        "**Why it matters for modeling:** a positivity-biased distribution means a "
        "naive model that just predicts ~4 for everything already looks 'accurate' "
        "on RMSE. This is exactly why we also report ranking metrics (Precision@K / "
        "Recall@K) and compare against a popularity baseline.",
    ]
    if share_high > 0.6:
        notes.append(
            f"**Anomaly to watch:** with {pct(share_high)} of ratings ≥ 4, the usable "
            "signal for *distinguishing* good from great books is thin. Centering each "
            "user on their own mean (Pearson similarity) helps correct for users who "
            "rate everything high."
        )
    return notes


def insight_user_activity(data: GoodreadsData) -> list[str]:
    rpu = ratings_per_user(data)
    p_low = (rpu < 5).mean()
    notes = [
        f"**Long-tail of activity:** the median user rated {rpu.median():.0f} books, "
        f"but the distribution is right-skewed (max = {rpu.max():.0f}).",
        f"**Cold-start users:** {pct(p_low)} of users have fewer than 5 ratings. "
        "Collaborative filtering has little to learn from these users, so the app "
        "warns when a selected reader is sparse and the popularity baseline becomes "
        "the safer fallback for them.",
    ]
    return notes


def insight_book_popularity(data: GoodreadsData) -> list[str]:
    rpb = ratings_per_book(data)
    top_share = rpb.sort_values(ascending=False).head(int(0.1 * len(rpb)) or 1).sum() / rpb.sum()
    p_low = (rpb < 5).mean()
    notes = [
        f"**Popularity is concentrated:** the top 10% of books capture roughly "
        f"{pct(top_share)} of all ratings - a classic long-tail / popularity-bias pattern.",
        f"**Cold-start books:** {pct(p_low)} of books have fewer than 5 ratings and are "
        "hard to recommend reliably; item-based CF similarity for them rests on very "
        "little evidence.",
        "**Modeling consequence:** popularity bias makes a 'recommend the popular stuff' "
        "baseline surprisingly strong, and it pushes CF to over-recommend blockbusters. "
        "The minimum-ratings filter on the Recommendation page is the lever that controls this.",
    ]
    return notes


def insight_sparsity(data: GoodreadsData) -> list[str]:
    return [
        f"**The matrix is {pct(data.sparsity, 3)} empty.** Out of "
        f"{data.n_users:,} users × {data.n_books:,} books = "
        f"{data.n_users * data.n_books:,} possible ratings, only "
        f"{data.n_ratings:,} exist.",
        "**Why sparsity is the core challenge:** most user pairs share zero co-rated "
        "books, so similarity estimates are noisy. This is the fundamental reason CF "
        "is hard and why neighborhood sizes (k) and minimum-overlap filters matter.",
    ]


def data_quality_flags(data: GoodreadsData) -> list[str]:
    """Surface a few checks and anomalies from the loaded data."""
    flags = []

    dupes = data.ratings.duplicated(subset=["user_id", "book_id"]).sum()
    if dupes:
        flags.append(
            f"⚠️ **{dupes:,} duplicate (user, book) rating pairs** were found. These "
            "can leak between train and test splits and inflate similarity; consider "
            "de-duplicating (keep last) before production training."
        )
    else:
        flags.append("✅ No duplicate (user, book) rating pairs detected.")

    lo, hi = data.rating_scale
    out_of_range = ((data.ratings["rating"] < lo) | (data.ratings["rating"] > hi)).sum()
    if out_of_range:
        flags.append(f"⚠️ **{out_of_range:,} ratings fall outside the {lo:g}–{hi:g} scale.**")

    rated_ids = set(data.ratings["book_id"].unique())
    catalog_ids = set(data.books["book_id"].unique())
    only_catalog = len(catalog_ids - rated_ids)
    only_rated = len(rated_ids - catalog_ids)
    if only_rated:
        flags.append(
            f"⚠️ **{only_rated:,} books have ratings but no catalog metadata** - they "
            "will show as 'Book <id>' and weaken content-based explanations."
        )
    if only_catalog:
        flags.append(
            f"ℹ️ **{only_catalog:,} catalogued books have zero ratings** - pure cold-start "
            "items that CF cannot reach at all."
        )

    rpu = ratings_per_user(data)
    one_shot = int((rpu == 1).sum())
    if one_shot:
        flags.append(
            f"❓ **{one_shot:,} users rated exactly one book.** Question for the analyst: "
            "include them (they add noise to neighborhoods) or filter them out before training?"
        )

    return flags
