"""Evaluation helpers for recommender models."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .data_loader import GoodreadsData
from .preprocessing import SplitData
from .recommenders import PopularityRecommender, SurpriseRecommender


def precision_recall_at_k(predictions, top_n: int = 10, threshold: float = 4.0):
    """Compute average Precision@K and Recall@K across users."""
    user_data = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_data[uid].append((est, true_r))

    precisions, recalls = [], []
    for items in user_data.values():
        items.sort(key=lambda x: x[0], reverse=True)
        n_relevant = sum(1 for _, t in items if t >= threshold)
        n_hits = sum(1 for _, t in items[:top_n] if t >= threshold)
        precisions.append(n_hits / top_n)
        if n_relevant > 0:
            recalls.append(n_hits / n_relevant)
    return float(np.mean(precisions)), float(np.mean(recalls))


def _baseline_predictions(model: PopularityRecommender, testset):
    """Build surprise-style predictions for the popularity baseline."""
    preds = []
    for uid, iid, true_r in testset:
        est = model.predict(uid, iid)
        preds.append((uid, iid, true_r, est, None))
    return preds


def rmse_from_predictions(predictions) -> float:
    """RMSE over a prediction list of (uid, iid, true_r, est, details)."""
    errs = [(true_r - est) ** 2 for _, _, true_r, est, _ in predictions]
    return float(np.sqrt(np.mean(errs))) if errs else float("nan")


def evaluate_models(
    data: GoodreadsData,
    split: SplitData,
    models: dict,
    top_n: int = 10,
    threshold: float = 4.0,
) -> pd.DataFrame:
    """Fit each model and return a comparison table."""
    rows = []
    for name, model in models.items():
        if isinstance(model, PopularityRecommender):
            train_df = _trainset_to_df(split.trainset)
            model.fit(data, ratings_df=train_df)
            preds = _baseline_predictions(model, split.testset)
            note = ("Non-personalized weighted mean trained on the same hold-out split "
                    "as CF. Often surprisingly strong because of popularity bias.")
        else:  # SurpriseRecommender
            model.fit_on_trainset(split.trainset, data)
            preds = model.algo.test(split.testset)
            note = _surprise_note(model)

        rmse = rmse_from_predictions(preds)
        p, r = precision_recall_at_k(preds, top_n=top_n, threshold=threshold)
        rows.append({
            "Model": name,
            "RMSE": round(rmse, 4),
            f"Precision@{top_n}": round(p, 4),
            f"Recall@{top_n}": round(r, 4),
            "Notes": note,
        })

    df = pd.DataFrame(rows)
    return df.sort_values(f"Precision@{top_n}", ascending=False).reset_index(drop=True)


def _trainset_to_df(trainset) -> pd.DataFrame:
    """Rebuild a (user_id, book_id, rating) DataFrame from a surprise Trainset."""
    rows = [(trainset.to_raw_uid(u), trainset.to_raw_iid(i), r)
            for (u, i, r) in trainset.all_ratings()]
    return pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])


def _surprise_note(model: SurpriseRecommender) -> str:
    if model.kind == "baseline":
        return "BaselineOnly: global mean + learned user/item bias (mu + b_u + b_i)."
    if model.kind == "ubcf":
        return "User-based CF: 'readers like you'. Pearson centers per-user rating bias."
    if model.kind == "ibcf":
        return "Item-based CF: 'because you liked X'. Cosine over co-rating patterns."
    return "SVD latent factors: compresses taste into dimensions; robust to sparsity."


def best_by_rmse(metrics: pd.DataFrame) -> str:
    return metrics.loc[metrics["RMSE"].idxmin(), "Model"]


def best_by_precision(metrics: pd.DataFrame, top_n: int = 10) -> str:
    col = f"Precision@{top_n}"
    return metrics.loc[metrics[col].idxmax(), "Model"]


def best_cf_by_precision(metrics: pd.DataFrame, top_n: int = 10) -> str:
    """Return the best collaborative-filtering model by Precision@K."""
    col = f"Precision@{top_n}"
    cf = metrics[~metrics["Model"].str.contains("Baseline|Popularity", case=False)]
    if cf.empty:
        return best_by_precision(metrics, top_n)
    return cf.loc[cf[col].idxmax(), "Model"]


def diversity_report(recommendations: list) -> dict:
    """Summarize author diversity and popularity skew for one recommendation list."""
    if not recommendations:
        return {"n": 0, "unique_authors": 0, "author_diversity": 0.0,
                "avg_n_ratings": 0.0, "popularity_skew": 0.0, "verdict": "No items to assess."}

    authors = [r.author for r in recommendations if r.author]
    n = len(recommendations)
    unique_authors = len(set(authors)) if authors else n
    author_diversity = unique_authors / n if n else 0.0

    counts = [r.n_ratings for r in recommendations]
    avg_counts = float(np.mean(counts)) if counts else 0.0
    popularity_skew = float(np.mean([np.log10(c + 1) for c in counts]) / 6.0) if counts else 0.0

    if author_diversity >= 0.8 and popularity_skew < 0.6:
        verdict = ("High author diversity and balanced popularity - a varied list "
                   "that isn't just blockbusters.")
    elif author_diversity < 0.5:
        verdict = ("Low author diversity: several picks share an author, so the list "
                   "may feel repetitive despite good accuracy.")
    elif popularity_skew >= 0.6:
        verdict = ("Popularity-skewed: the list leans on heavily-rated mega-hits, a "
                   "classic accuracy-vs-novelty trade-off. Try item-based CF or a "
                   "higher min-ratings filter for more niche picks.")
    else:
        verdict = "Reasonably balanced list on both author diversity and popularity."

    return {
        "n": n,
        "unique_authors": unique_authors,
        "author_diversity": round(author_diversity, 3),
        "avg_n_ratings": round(avg_counts, 1),
        "popularity_skew": round(popularity_skew, 3),
        "verdict": verdict,
    }
