"""Deeper evaluation helpers for the model-lab page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .data_loader import GoodreadsData


def _as_surprise_dataset(data: GoodreadsData):
    """Build a `surprise` dataset from the current ratings table."""
    from surprise import Dataset, Reader

    reader = Reader(rating_scale=data.rating_scale)
    return Dataset.load_from_df(
        data.ratings[["user_id", "book_id", "rating"]], reader
    )


# Keep the grid small enough that cached runs stay manageable.
DEFAULT_SVD_GRID = {
    "n_factors": [20, 50, 100],
    "n_epochs": [20, 30],
    "lr_all": [0.005, 0.01],
    "reg_all": [0.02, 0.1],
}


@dataclass
class TuningResult:
    best_params: dict
    best_rmse: float
    table: pd.DataFrame
    baseline_rmse: float

    @property
    def improvement(self) -> float:
        """Absolute RMSE reduction vs the untuned default (positive = better)."""
        return self.baseline_rmse - self.best_rmse


def tune_svd(
    data: GoodreadsData,
    param_grid: Optional[dict] = None,
    cv: int = 3,
    random_state: int = 6604,
) -> TuningResult:
    """Run a cross-validated grid search over SVD hyperparameters."""
    from surprise import SVD
    from surprise.model_selection import GridSearchCV, cross_validate

    grid = param_grid or DEFAULT_SVD_GRID
    ds = _as_surprise_dataset(data)

    gs = GridSearchCV(SVD, grid, measures=["rmse"], cv=cv, n_jobs=1)
    gs.fit(ds)

    results = pd.DataFrame(gs.cv_results)
    keep = [c for c in results.columns
            if c.startswith("param_") or c in ("mean_test_rmse", "std_test_rmse")]
    table = results[keep].copy()
    table.columns = [c.replace("param_", "").replace("mean_test_rmse", "cv_rmse")
                     .replace("std_test_rmse", "cv_rmse_std") for c in table.columns]
    table = table.sort_values("cv_rmse").reset_index(drop=True)
    table["cv_rmse"] = table["cv_rmse"].round(4)
    table["cv_rmse_std"] = table["cv_rmse_std"].round(4)

    best_params = dict(gs.best_params["rmse"])

    base_cv = cross_validate(SVD(n_factors=50, random_state=random_state), ds,
                             measures=["rmse"], cv=cv, n_jobs=1, verbose=False)
    baseline_rmse = float(np.mean(base_cv["test_rmse"]))

    return TuningResult(
        best_params=best_params,
        best_rmse=round(float(gs.best_score["rmse"]), 4),
        table=table,
        baseline_rmse=round(baseline_rmse, 4),
    )


def validation_curve_svd(
    data: GoodreadsData,
    factor_values=(5, 10, 20, 50, 100, 150),
    cv: int = 3,
    random_state: int = 6604,
) -> pd.DataFrame:
    """Measure train and CV RMSE as the number of SVD factors changes."""
    from surprise import SVD
    from surprise.model_selection import cross_validate

    ds = _as_surprise_dataset(data)
    rows = []
    for nf in factor_values:
        res = cross_validate(
            SVD(n_factors=nf, random_state=random_state), ds,
            measures=["rmse"], cv=cv, n_jobs=1, verbose=False,
            return_train_measures=True,
        )
        rows.append({
            "n_factors": nf,
            "train_rmse": round(float(np.mean(res["train_rmse"])), 4),
            "cv_rmse": round(float(np.mean(res["test_rmse"])), 4),
            "cv_rmse_std": round(float(np.std(res["test_rmse"])), 4),
        })
    return pd.DataFrame(rows)


def learning_curve_svd(
    data: GoodreadsData,
    fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
    test_size: float = 0.1,
    n_factors: int = 50,
    random_state: int = 6604,
) -> pd.DataFrame:
    """Measure held-out RMSE as the training sample grows."""
    from surprise import SVD, Dataset, Reader
    from surprise.model_selection import train_test_split
    from surprise import accuracy

    rng = np.random.default_rng(random_state)
    ratings = data.ratings[["user_id", "book_id", "rating"]].reset_index(drop=True)

    reader = Reader(rating_scale=data.rating_scale)
    full_ds = Dataset.load_from_df(ratings, reader)
    trainset_full, testset = train_test_split(
        full_ds, test_size=test_size, random_state=random_state)

    train_rows = pd.DataFrame(
        [(trainset_full.to_raw_uid(u), trainset_full.to_raw_iid(i), r)
         for (u, i, r) in trainset_full.all_ratings()],
        columns=["user_id", "book_id", "rating"],
    )

    rows = []
    n = len(train_rows)
    for frac in fractions:
        k = max(1, int(frac * n))
        idx = rng.permutation(n)[:k]
        sub = train_rows.iloc[idx]
        sub_ds = Dataset.load_from_df(sub, reader)
        sub_trainset = sub_ds.build_full_trainset()
        algo = SVD(n_factors=n_factors, random_state=random_state)
        algo.fit(sub_trainset)
        preds = algo.test(testset)
        rows.append({
            "train_fraction": frac,
            "n_train_ratings": k,
            "holdout_rmse": round(accuracy.rmse(preds, verbose=False), 4),
        })
    return pd.DataFrame(rows)


def kfold_cv_rmse(
    data: GoodreadsData,
    cv: int = 5,
    random_state: int = 6604,
    svd_params: Optional[dict] = None,
) -> pd.DataFrame:
    """Return mean and std RMSE across folds for the main models."""
    from surprise import KNNBasic, SVD
    from surprise.model_selection import cross_validate

    ds = _as_surprise_dataset(data)
    algos = {
        "UBCF (pearson, k=50)": KNNBasic(
            k=50, sim_options={"name": "pearson", "user_based": True}, verbose=False),
        "IBCF (cosine, k=50)": KNNBasic(
            k=50, sim_options={"name": "cosine", "user_based": False}, verbose=False),
        "SVD (50 factors)": SVD(n_factors=50, random_state=random_state),
    }
    if svd_params:
        algos["SVD (tuned)"] = SVD(random_state=random_state, **svd_params)

    rows = []
    for name, algo in algos.items():
        res = cross_validate(algo, ds, measures=["rmse"], cv=cv,
                             n_jobs=1, verbose=False)
        rmses = res["test_rmse"]
        rows.append({
            "Model": name,
            "CV RMSE (mean)": round(float(np.mean(rmses)), 4),
            "CV RMSE (std)": round(float(np.std(rmses)), 4),
            "folds": cv,
        })
    return pd.DataFrame(rows).sort_values("CV RMSE (mean)").reset_index(drop=True)


def _holdout_predictions(data: GoodreadsData, test_size: float, n_factors: int,
                         random_state: int):
    """Fit SVD on a split and return a tidy predictions frame for error slicing."""
    from surprise import SVD, Dataset, Reader
    from surprise.model_selection import train_test_split

    reader = Reader(rating_scale=data.rating_scale)
    ds = Dataset.load_from_df(
        data.ratings[["user_id", "book_id", "rating"]], reader)
    trainset, testset = train_test_split(
        ds, test_size=test_size, random_state=random_state)
    algo = SVD(n_factors=n_factors, random_state=random_state)
    algo.fit(trainset)
    preds = algo.test(testset)
    return pd.DataFrame(
        [(p.uid, p.iid, p.r_ui, p.est, p.r_ui - p.est) for p in preds],
        columns=["user_id", "book_id", "true_r", "pred_r", "error"],
    )


def error_by_true_rating(
    data: GoodreadsData, test_size: float = 0.1,
    n_factors: int = 50, random_state: int = 6604,
) -> pd.DataFrame:
    """RMSE and mean signed error bucketed by the TRUE star rating (1-5)."""
    df = _holdout_predictions(data, test_size, n_factors, random_state)
    df["bucket"] = df["true_r"].round().astype(int)
    out = df.groupby("bucket").agg(
        n=("error", "size"),
        rmse=("error", lambda e: float(np.sqrt(np.mean(e ** 2)))),
        mean_signed_error=("error", "mean"),
    ).reset_index().rename(columns={"bucket": "true_rating"})
    out["rmse"] = out["rmse"].round(4)
    out["mean_signed_error"] = out["mean_signed_error"].round(4)
    return out


def error_by_user_activity(
    data: GoodreadsData, test_size: float = 0.1, n_buckets: int = 4,
    n_factors: int = 50, random_state: int = 6604,
) -> pd.DataFrame:
    """Bucket RMSE by how active each user is in the data."""
    df = _holdout_predictions(data, test_size, n_factors, random_state)
    activity = data.ratings.groupby("user_id").size()
    df["activity"] = df["user_id"].map(activity).fillna(0).astype(int)

    try:
        df["q"] = pd.qcut(df["activity"], q=n_buckets, duplicates="drop")
    except ValueError:
        df["q"] = pd.cut(df["activity"], bins=n_buckets)

    out = df.groupby("q", observed=True).agg(
        n=("error", "size"),
        min_activity=("activity", "min"),
        max_activity=("activity", "max"),
        rmse=("error", lambda e: float(np.sqrt(np.mean(e ** 2)))),
    ).reset_index(drop=True)
    out["rmse"] = out["rmse"].round(4)
    out["activity_range"] = (out["min_activity"].astype(str) + "–"
                             + out["max_activity"].astype(str) + " ratings")
    labels = ["Coldest", "Cooler", "Warmer", "Most active"]
    out["segment"] = [labels[i] if i < len(labels) else f"Q{i+1}"
                      for i in range(len(out))]
    return out[["segment", "activity_range", "n", "rmse"]]


def eda_decisions(data: GoodreadsData) -> pd.DataFrame:
    """Return a small finding-to-decision table from the EDA results."""
    rpu = data.ratings.groupby("user_id").size()
    rpb = data.ratings.groupby("book_id").size()
    pos_share = float((data.ratings["rating"] >= 4).mean())

    rows = [
        ("Sparsity",
         f"{data.sparsity:.1%} of user x book cells are empty",
         "Subsample to a DENSE core so CF has real co-rating overlap; still report "
         "full-data sparsity on Diagnostics."),
        ("Rating skew",
         f"{pos_share:.0%} of ratings are 4★ or 5★ (positivity bias)",
         "Use a strong popularity baseline and threshold relevance at 4★ for "
         "Precision/Recall so 'liked' is meaningful."),
        ("Long tail",
         f"Median book has {int(rpb.median())} ratings; top books have "
         f"{int(rpb.max()):,}",
         "Apply a min-ratings filter on candidates so CF can't rank a book highly "
         "on one stray rating."),
        ("User activity",
         f"Median user has {int(rpu.median())} ratings "
         f"(range {int(rpu.min())}–{int(rpu.max())})",
         "Expect a cold-start tail; keep a popularity-style fallback for sparse "
         "profiles and report error by user activity."),
    ]
    return pd.DataFrame(rows, columns=["Finding", "What the data shows", "Modeling decision"])
