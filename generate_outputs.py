"""
generate_outputs.py
-------------------
Reproducible offline pipeline that regenerates the artifacts in /outputs:

    outputs/model_metrics.csv         - the model bake-off table
    outputs/sample_recommendations.csv- Top-N for a few example users (final UBCF model)

Run from the project root:
    python generate_outputs.py

This is the same modeling pipeline the Streamlit app runs interactively, captured
as a script so an instructor can reproduce the headline numbers without launching
the UI. It is intentionally small and linear so each stage is easy to follow.
"""

from __future__ import annotations

import json
import os

import pandas as pd

from src.data_loader import load_goodreads
from src.preprocessing import build_surprise_split, notebook_modeling_data
from src.recommenders import build_model_zoo, SurpriseRecommender
from src.evaluation import evaluate_models
from src import model_lab

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
TOP_N = 10


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1-2. Load + split -----------------------------------------------------
    # Full dataset (no subsample) + the class split (20% hold-out, seed 1738) so
    # the numbers here exactly match the group notebook / the live app.
    print("Loading Goodreads data...")
    data = load_goodreads()
    model_data = notebook_modeling_data(data, min_book_ratings=5)
    print(f"  users={data.n_users:,}  books={data.n_books:,}  "
          f"ratings={data.n_ratings:,}  sparsity={data.sparsity:.3f}")
    split = build_surprise_split(model_data, test_size=0.1, random_state=1738)

    # 3. Hyperparameter tuning (cross-validated grid search over SVD) -------
    # This is the "improve the score" step: we search SVD's knobs with CV and
    # save the winning config so the app and the bake-off can use a TUNED SVD
    # rather than the untuned default.
    print("Tuning SVD via cross-validated grid search...")
    tuning = model_lab.tune_svd(data, cv=3)
    tuning.table.to_csv(os.path.join(OUTPUT_DIR, "svd_tuning.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "svd_best_params.json"), "w") as f:
        json.dump({"best_params": tuning.best_params,
                   "best_cv_rmse": tuning.best_rmse,
                   "baseline_cv_rmse": tuning.baseline_rmse,
                   "improvement": round(tuning.improvement, 4)}, f, indent=2)
    print(f"  best params: {tuning.best_params}")
    print(f"  CV RMSE {tuning.best_rmse} vs untuned {tuning.baseline_rmse} "
          f"(improved {tuning.improvement:+.4f})")

    # 4. Train + evaluate the notebook bake-off models ---------------------
    print("Training & evaluating notebook bake-off models (baseline, UBCF, IBCF)...")
    zoo = build_model_zoo(svd=False, tuned_svd_params=tuning.best_params)
    metrics = evaluate_models(model_data, split, zoo, top_n=TOP_N)
    metrics = metrics.sort_values("RMSE").reset_index(drop=True)
    metrics.to_csv(os.path.join(OUTPUT_DIR, "model_metrics.csv"), index=False)
    print(metrics.to_string(index=False))

    # Also persist the deeper diagnostics so the app can render them instantly.
    print("Computing evaluation curves & error analysis...")
    model_lab.validation_curve_svd(data, cv=3).to_csv(
        os.path.join(OUTPUT_DIR, "svd_validation_curve.csv"), index=False)
    model_lab.learning_curve_svd(data).to_csv(
        os.path.join(OUTPUT_DIR, "svd_learning_curve.csv"), index=False)
    model_lab.kfold_cv_rmse(data, cv=5, svd_params=tuning.best_params).to_csv(
        os.path.join(OUTPUT_DIR, "kfold_cv_rmse.csv"), index=False)
    model_lab.error_by_true_rating(data).to_csv(
        os.path.join(OUTPUT_DIR, "error_by_true_rating.csv"), index=False)
    model_lab.error_by_user_activity(data).to_csv(
        os.path.join(OUTPUT_DIR, "error_by_user_activity.csv"), index=False)

    # 8. Generate Top-N from the final notebook-selected UBCF model
    live_model_name = "UBCF (pearson, k=50)"
    print(f"\nLive recommendation model: {live_model_name}")
    best_cf = _rebuild_named(live_model_name, tuned_params=tuning.best_params).fit(model_data)

    sample_users = (
        model_data.ratings.groupby("user_id").size().sort_values(ascending=False)
        .head(5).index.tolist()
    )
    rows = []
    for uid in sample_users:
        for rec in best_cf.recommend(uid, top_n=TOP_N, min_ratings=20):
            d = rec.as_dict()
            d["user_id"] = uid
            rows.append(d)
    sample_df = pd.DataFrame(rows)
    sample_df.to_csv(os.path.join(OUTPUT_DIR, "sample_recommendations.csv"), index=False)
    print(f"Wrote {len(sample_df)} sample recommendations for "
          f"{len(sample_users)} users -> outputs/sample_recommendations.csv")


def _rebuild_named(name: str, tuned_params: dict | None = None) -> SurpriseRecommender:
    """Recreate a fresh model instance from its display name (for full-data fit)."""
    # The final notebook-selected UBCF model used k=50 with Pearson similarity.
    if "UBCF" in name:
        return SurpriseRecommender.user_based(k=50, similarity="pearson")
    if "IBCF" in name:
        return SurpriseRecommender.item_based(k=50, similarity="cosine")
    if name == "SVD (tuned)" and tuned_params:
        return SurpriseRecommender.tuned_svd(tuned_params)
    return SurpriseRecommender.svd(n_factors=50)


if __name__ == "__main__":
    main()
