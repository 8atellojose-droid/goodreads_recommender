# Goodreads AI Recommendation Lab

A polished, modular **Streamlit** application for a graduate business-analytics
project on recommender systems, built on the Goodreads (goodbooks-10k) dataset.

It explores the data, trains and **compares several recommendation models** on the
**full dataset**, evaluates them with both rating-accuracy and ranking metrics,
**tunes SVD with cross-validated grid search**, and adds an **LLM personalization
layer** that re-ranks (but never invents) collaborative-filtering recommendations.

---

## What it does

| Capability | Detail |
|---|---|
| **EDA** | Rating distribution, most/highest-rated books, per-user & per-book activity, sparsity, and **automatic written insights + data-quality flags** under every chart. |
| **Models** | **BaselineOnly** bias model (μ + bᵤ + bᵢ), **User-based CF** (Pearson, k=50 for the final live model), **Item-based CF** (cosine, k=50 in the final bake-off), **SVD**, and a **cross-validation-tuned SVD** — the collaborative-filtering models use `scikit-surprise`. |
| **Evaluation (Model Lab)** | **RMSE** (accuracy) and **Precision@K / Recall@K** (ranking), plus **SVD hyperparameter tuning**, **validation/learning curves** (bias-variance), **k-fold CV**, and **error analysis** by true rating and user activity (cold-start). |
| **AI re-ranking** | Gemini (with a transparent **local mock fallback**) re-orders **our UBCF (Pearson, k=50)** Top-N by the user's mood/genre/goals. Hard guardrail: **candidates only, never invents books.** |
| **Additional features** | **Reading Buddies** uses our UBCF neighbour model, and **Book Club Companion** generates discussion questions inside the app. |
| **Diagnostics** | Sparsity, cold-start counts, popularity-bias (Gini), plain-English explanations. |

---

## Project structure

```
goodreads_recommender/
├── app.py                  # Streamlit app (sidebar navigation)
├── generate_outputs.py     # reproducible offline pipeline -> outputs/*.csv
├── requirements.txt
├── README.md
├── data/
│   ├── Ratings.csv         # user_id, book_id, rating
│   └── Books.csv           # book metadata (title, authors, avg_rating, ...)
├── src/
│   ├── utils.py            # column detection, sparsity, API-key handling
│   ├── data_loader.py      # load + normalize CSVs into a tidy schema
│   ├── eda.py              # distributions + auto insights + data-quality flags
│   ├── preprocessing.py    # surprise train/test split + cold-start diagnostics
│   ├── recommenders.py     # BaselineOnly, UBCF, IBCF, SVD (+tuned), popularity
│   ├── evaluation.py       # RMSE, Precision@K, Recall@K, diversity report
│   ├── model_lab.py        # SVD tuning, validation/learning curves, k-fold, error analysis
│   └── llm_reranker.py     # Gemini + local-mock re-ranker with guardrails
└── outputs/
    ├── model_metrics.csv
    └── sample_recommendations.csv
```

---

## How to run

```bash
# 1. Create a virtual environment (tested locally on Python 3.13)
#    Example:
#    python3 -m venv .venv
#    source .venv/bin/activate

# 2. install deps
pip install -r requirements.txt

# 3. launch the app FROM THIS FOLDER (so it finds ./data)
streamlit run app.py
```

The app opens in your browser. Use the **sidebar** to switch pages and to adjust
the dataset sample size / random seed.

> **Note on `scikit-surprise`:** the project was tested locally in a fresh virtual
> environment. If the wheel/build ever fails on another machine, try Python 3.11
> or 3.12. The app degrades gracefully and tells you on-screen if a modeling library
> is missing.

### Regenerate the output CSVs (optional)

```bash
python generate_outputs.py
```

---

## AI re-ranking (Gemini) — optional

The app works fully **without any API key** using a transparent local mock
re-ranker. To use real Gemini re-ranking, provide a key via **environment
variable** or **Streamlit secrets** — it is *never* hard-coded.

```bash
# Option A: environment variable
export GEMINI_API_KEY="your-key-here"

# Option B: copy .streamlit/secrets.example.toml -> .streamlit/secrets.toml
# GEMINI_API_KEY = "your-key-here"
```

The re-ranking prompt enforces *"You may only rank the candidate books provided.
Do not invent or add new books."* — and the code additionally intersects the LLM
output against the candidate list, so a hallucinated title can never reach the user.

## Deploy to Streamlit Community Cloud

This project is ready to deploy with **Streamlit Community Cloud**.

Use these exact settings:

- **Repository:** your GitHub repo containing this `goodreads_recommender/` folder
- **Branch:** usually `main`
- **Main file path:** `app.py`
- **Python dependencies:** already listed in `requirements.txt`
- **Secret name:** `GEMINI_API_KEY`

Recommended deployment flow:

1. Push this folder to GitHub as its own repository, or make sure `app.py`,
   `src/`, `data/`, `outputs/`, `requirements.txt`, and `.streamlit/config.toml`
   are all in the deployed repo.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Choose the repo, branch, and `app.py` as the entrypoint.
4. Open **Advanced settings** and choose **Python 3.11** for the deployment.
   Streamlit Community Cloud now sets Python versions in the deployment UI rather
   than through `runtime.txt`, and Python 3.11 is a safer choice for
   `scikit-surprise`.
5. Click **Deploy**.
6. After the app is live, open the app dashboard and add this secret in
   **Settings → Secrets**:

```toml
GEMINI_API_KEY = "your-key-here"
```

Without that secret, the app still works and clearly labels its **local fallback**
mode for the AI features.

## Clean submission checklist

- No API key is included in this folder. Use the example secrets file locally only.
- `outputs/user_ratings.csv` and `outputs/user_dismissed.csv` are app-generated state,
  not required inputs. The project reproduces from `data/Books.csv` and `data/Ratings.csv`.
- The offline metrics pipeline regenerates the notebook-aligned Baseline / UBCF /
  IBCF comparison with the **same cleaning step and 90/10 hold-out split (seed 1738)**,
  so the bake-off matches our modeling notebook.

---

## The pages

1. **Overview** – title, headline metric cards, project explanation.
2. **Data Explorer** – distributions + most/highest-rated books + auto-insights.
3. **Reader Profile** – a selected user's history, favourites, cold-start warning.
4. **Book Club Companion** – pick a title and generate discussion prompts with Gemini or the local fallback.
5. **Reading Buddies** – find the closest user neighbour and browse books they loved that you have not rated.
6. **Recommendation Engine** – pick user/model/K/filters → recommendation cards + **diversity score**.
7. **AI Re-Ranking** – personalize our UBCF (Pearson, k=50) Top-N with an LLM; side-by-side comparison.
8. **Model Lab** – metrics table + SVD tuning, validation/learning curves, k-fold CV, and error analysis (where each model fails).
9. **Diagnostics & Limitations** – sparsity, cold start, popularity bias, plain-English notes.
10. **Methodology** – the full modeling pipeline, step by step.

---

## Robustness / flexible column detection

The loader auto-detects common column-name variants, so a grader can drop in a
differently-headed file and it still works:

- user: `user_id`, `user`, `reviewerID`, …
- book: `book_id`, `item_id`, `book`, …
- rating: `rating`, `stars`, `score`
- plus `title`, `author(s)`, `average_rating`, `ratings_count`, `genre/shelves`, …

If a **required** column is missing, the app shows a clear error rather than crashing.

---

## Modeling choices worth noting (for review)

- **Why train on the full dataset?** The live recommenders are fit on the full
  cleaned ratings matrix (no subsample) so the app uses as much signal as possible
  once the final model choice is made.
- **Why do the bake-off numbers match the notebook?** The main Baseline / UBCF / IBCF
  comparison follows the notebook's cleaning step (remove books with fewer than 5 ratings)
  and uses the same 90/10 split with seed 1738.
- **Why a `BaselineOnly` baseline?** It predicts μ + bᵤ + bᵢ (global mean plus
  learned user/item bias) — the same baseline taught in class and a genuinely
  strong, honest bar for the CF models to beat.
- **Why tune SVD?** A cross-validated grid search over its factors/epochs/learning
  rate/regularization squeezes out the best RMSE, which strengthens the evaluation
  comparison, even though the final live Top-N flow follows our
  UBCF model.
- **Why the LLM only re-ranks?** Collaborative filtering supplies *what* you are
  statistically likely to enjoy; the LLM personalizes the *order* by mood/goals.
  Generation is disabled by prompt and enforced in code.
- **Which model powers the live app?** The app centers the user experience on
  **our UBCF (pearson, k=50)** for the live Top-N flow, while the same UBCF family also powers the neighbour-based
  Reading Buddies feature.
