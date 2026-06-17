"""Recommendation models used by the app."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import pandas as pd

from .data_loader import GoodreadsData


@dataclass
class Recommendation:
    book_id: object
    title: str
    author: Optional[str]
    predicted_rating: float          # model's estimated score for THIS user
    avg_rating: Optional[float]      # global mean rating of the book
    n_ratings: int                   # how many people rated it (evidence)
    model: str                       # which model produced this
    reason: str                      # plain-English "why recommended"

    def as_dict(self) -> dict:
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "predicted_rating": round(float(self.predicted_rating), 3),
            "avg_rating": None if self.avg_rating is None else round(float(self.avg_rating), 2),
            "n_ratings": int(self.n_ratings),
            "model": self.model,
            "reason": self.reason,
        }


class _CatalogStats:
    """Precompute per-book and per-user lookups used by recommenders."""

    def __init__(self, data: GoodreadsData):
        agg = data.ratings.groupby("book_id").agg(
            n_ratings=("rating", "size"),
            mean_rating=("rating", "mean"),
        )
        self.n_ratings = agg["n_ratings"].to_dict()
        self.mean_rating = agg["mean_rating"].to_dict()
        self.title_of = data.title_lookup()
        self.has_author = "author" in data.books.columns
        self.author_of = (
            dict(zip(data.books["book_id"], data.books["author"]))
            if self.has_author else {}
        )
        self._seen = data.ratings.groupby("user_id")["book_id"].apply(set).to_dict()

    def seen_by(self, user_id) -> set:
        return self._seen.get(user_id, set())

    def popular_books(self, min_ratings: int) -> set:
        return {b for b, c in self.n_ratings.items() if c >= min_ratings}

    def meta(self, book_id):
        return (
            self.title_of.get(book_id, f"Book {book_id}"),
            self.author_of.get(book_id) if self.has_author else None,
            self.mean_rating.get(book_id),
            int(self.n_ratings.get(book_id, 0)),
        )


class PopularityRecommender:
    """Non-personalized baseline using a weighted mean rating."""

    name = "Popularity Baseline"

    def __init__(self, min_votes: int = 50):
        self.min_votes = min_votes
        self._stats: Optional[_CatalogStats] = None
        self._global_mean = 0.0

    def fit(self, data: GoodreadsData, ratings_df: Optional[pd.DataFrame] = None):
        """Fit on all ratings or on a supplied training subset."""
        training_data = (
            replace(data, ratings=ratings_df.reset_index(drop=True))
            if ratings_df is not None else data
        )
        self._stats = _CatalogStats(training_data)
        self._global_mean = float(training_data.ratings["rating"].mean())
        self._data = training_data
        return self

    def predict(self, user_id, book_id) -> float:
        v = self._stats.n_ratings.get(book_id, 0)
        r = self._stats.mean_rating.get(book_id, self._global_mean)
        m = self.min_votes
        return (v / (v + m)) * r + (m / (v + m)) * self._global_mean

    def recommend(self, user_id, top_n=10, min_ratings=20,
                  min_avg_rating=0.0, exclude_seen=True) -> list[Recommendation]:
        seen = self._stats.seen_by(user_id) if exclude_seen else set()
        candidates = self._stats.popular_books(min_ratings)
        scored = []
        for b in candidates:
            if b in seen:
                continue
            title, author, avg, n = self._stats.meta(b)
            if avg is None or avg < min_avg_rating:
                continue
            score = self.predict(user_id, b)
            reason = (
                f"Popular and well-liked overall ({avg:.2f}★ from {n:,} readers). "
                "Recommended to everyone as a strong non-personalized baseline."
            )
            scored.append(Recommendation(b, title, author, score, avg, n,
                                         self.name, reason))
        scored.sort(key=lambda r: -r.predicted_rating)
        return scored[:top_n]


class SurpriseRecommender:
    """Small wrapper around a fitted `surprise` recommender."""

    def __init__(self, algo, name: str, kind: str):
        self.algo = algo            # an *unfitted* surprise algorithm
        self.name = name
        self.kind = kind            # 'ubcf' | 'ibcf' | 'svd'
        self._stats: Optional[_CatalogStats] = None

    @classmethod
    def baseline(cls):
        """Bias-only baseline from `surprise`."""
        from surprise import BaselineOnly
        return cls(BaselineOnly(verbose=False), "Baseline (bias model)", "baseline")

    @classmethod
    def user_based(cls, k: int = 10, similarity: str = "pearson"):
        from surprise import KNNBasic
        algo = KNNBasic(k=k, sim_options={"name": similarity, "user_based": True},
                        verbose=False)
        return cls(algo, f"UBCF ({similarity}, k={k})", "ubcf")

    @classmethod
    def item_based(cls, k: int = 10, similarity: str = "cosine"):
        from surprise import KNNBasic
        algo = KNNBasic(k=k, sim_options={"name": similarity, "user_based": False},
                        verbose=False)
        return cls(algo, f"IBCF ({similarity}, k={k})", "ibcf")

    @classmethod
    def svd(cls, n_factors: int = 50, random_state: int = 6604):
        from surprise import SVD
        algo = SVD(n_factors=n_factors, random_state=random_state)
        return cls(algo, f"SVD ({n_factors} factors)", "svd")

    @classmethod
    def tuned_svd(cls, params: dict, random_state: int = 6604):
        """SVD initialized from a tuning result."""
        from surprise import SVD
        kwargs = {k: v for k, v in params.items()
                  if k in {"n_factors", "n_epochs", "lr_all", "reg_all"}}
        algo = SVD(random_state=random_state, **kwargs)
        return cls(algo, "SVD (tuned)", "svd")

    def fit_on_trainset(self, trainset, data: GoodreadsData):
        """Fit on a `surprise` trainset."""
        self.algo.fit(trainset)
        self._stats = _CatalogStats(data)
        return self

    def fit(self, data: GoodreadsData):
        """Fit on the full ratings table."""
        from .preprocessing import build_full_trainset
        self.algo.fit(build_full_trainset(data))
        self._stats = _CatalogStats(data)
        return self

    def predict(self, user_id, book_id) -> float:
        return float(self.algo.predict(user_id, book_id).est)

    def recommend(self, user_id, top_n=10, min_ratings=20,
                  min_avg_rating=0.0, exclude_seen=True) -> list[Recommendation]:
        """Score unseen books and return the top results."""
        seen = self._stats.seen_by(user_id) if exclude_seen else set()
        candidates = self._stats.popular_books(min_ratings)
        scored = []
        for b in candidates:
            if b in seen:
                continue
            title, author, avg, n = self._stats.meta(b)
            if avg is None or avg < min_avg_rating:
                continue
            est = self.predict(user_id, b)
            scored.append(Recommendation(b, title, author, est, avg, n,
                                         self.name, self._explain(est, avg, n)))
        scored.sort(key=lambda r: -r.predicted_rating)
        return scored[:top_n]

    def _explain(self, est: float, avg: Optional[float], n: int) -> str:
        """Model-aware, human-readable justification for a recommendation."""
        if self.kind == "ubcf":
            lens = ("Readers with taste similar to yours rated this highly "
                    "(user-based collaborative filtering).")
        elif self.kind == "ibcf":
            lens = ("This book is rated similarly to ones you already enjoyed "
                    "(item-based collaborative filtering).")
        elif self.kind == "baseline":
            lens = ("Strong global rating once your personal rating bias is "
                    "accounted for (bias-only baseline model).")
        else:
            lens = ("Your latent taste factors align with this book's profile "
                    "(SVD matrix factorization).")
        avg_txt = f" Community average is {avg:.2f}★ across {n:,} ratings." if avg else ""
        return f"Predicted {est:.2f}★ for you. {lens}{avg_txt}"


def build_model_zoo(svd: bool = True, tuned_svd_params: Optional[dict] = None) -> dict:
    """Build the unfitted model set used for evaluation."""
    zoo = {
        "Baseline (bias model)": SurpriseRecommender.baseline(),
        "UBCF (pearson, k=50)": SurpriseRecommender.user_based(k=50, similarity="pearson"),
        "IBCF (cosine, k=50)": SurpriseRecommender.item_based(k=50, similarity="cosine"),
    }
    if svd:
        zoo["SVD (50 factors)"] = SurpriseRecommender.svd(n_factors=50)
        if tuned_svd_params:
            zoo["SVD (tuned)"] = SurpriseRecommender.tuned_svd(tuned_svd_params)
    return zoo
