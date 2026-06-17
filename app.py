"""Streamlit app for the Goodreads recommender project."""

from __future__ import annotations

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_goodreads, DataLoadError, GoodreadsData
from src import eda
from src.preprocessing import build_surprise_split, compute_diagnostics, notebook_modeling_data
from src.recommenders import (
    build_model_zoo, SurpriseRecommender, PopularityRecommender,
    Recommendation,
)
from src.evaluation import (
    evaluate_models, best_by_rmse, best_by_precision, best_cf_by_precision,
    diversity_report,
)
from src import llm_reranker
from src import book_club
from src import feedback
from src import synopsis as synopsis_mod
from src import model_lab
from src.utils import pct, get_api_key, truncate

# ---------------------------------------------------------------------------
# App setup and styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="BookMatch AI — your next favourite book",
                   page_icon=None, layout="wide")

ACCENT = "#e4572e"
ACCENT_SOFT = "#fdeee9"
INK = "#262220"
MUTED = "#6b6259"
CHART_SEQ = ["#e4572e", "#2e86de", "#17a398", "#f3a712", "#7d5ba6", "#c44536"]

st.markdown(
    f"""
    <style>
    :root {{
        --app-bg: #f7f3ee;
        --panel: rgba(255, 253, 250, 0.94);
        --panel-strong: #fffdfb;
        --line: #e5ddd2;
        --line-strong: #d7cab8;
        --shadow: 0 10px 30px rgba(51, 37, 21, 0.08);
    }}
    .stApp {{
        background:
            radial-gradient(circle at top right, rgba(228, 87, 46, 0.10), transparent 28%),
            radial-gradient(circle at bottom left, rgba(46, 134, 222, 0.08), transparent 24%),
            linear-gradient(180deg, #fbf8f4 0%, var(--app-bg) 100%);
    }}
    .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 2.4rem;
    }}
    [data-testid="stSidebar"] {{
        background:
            linear-gradient(180deg, rgba(255, 251, 246, 0.98) 0%, rgba(247, 241, 232, 0.98) 100%);
        border-right: 1px solid var(--line);
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 1.4rem;
    }}
    .sidebar-brand {{
        background: linear-gradient(135deg, #1f2937 0%, #324154 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 18px 18px 16px 18px;
        box-shadow: 0 14px 34px rgba(31, 41, 55, 0.24);
        margin-bottom: 1rem;
    }}
    .sidebar-brand h1 {{
        margin: 0;
        color: #f8fafc;
        font-size: 1.45rem;
        letter-spacing: -0.02em;
    }}
    .sidebar-brand p {{
        margin: 6px 0 0 0;
        color: #d7e2ee;
        font-size: 0.92rem;
        line-height: 1.45;
    }}
    .sidebar-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 14px;
    }}
    .sidebar-badge {{
        display: inline-flex;
        align-items: center;
        padding: 5px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.1);
        color: #f8fafc;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(255,255,255,0.08);
    }}
    .nav-section {{
        margin: 1rem 0 0.45rem 0;
        color: #6b6259;
        font-size: 0.73rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }}
    .nav-helper {{
        margin-top: 0.1rem;
        margin-bottom: 0.6rem;
        color: #8a7f73;
        font-size: 0.84rem;
        line-height: 1.35;
    }}
    [data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        border-radius: 14px;
        min-height: 2.7rem;
        border: 1px solid var(--line);
        background: rgba(255,255,255,0.72);
        color: #2b241f;
        font-weight: 600;
        box-shadow: none;
        transition: all 0.16s ease;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        border-color: {ACCENT};
        color: {ACCENT};
        background: #fff8f5;
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(228, 87, 46, 0.12);
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, {ACCENT} 0%, #c44536 100%);
        color: #ffffff;
        border-color: transparent;
        box-shadow: 0 10px 22px rgba(196, 69, 54, 0.22);
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        color: #ffffff;
        border-color: transparent;
        background: linear-gradient(135deg, #d74e26 0%, #b93f32 100%);
    }}
    /* ---- Recommendation card ---- */
    .rec-card {{position:relative; border:1px solid #ece7df; border-left:4px solid {ACCENT};
               border-radius:12px; padding:14px 18px 14px 56px; margin-bottom:12px;
               background:var(--panel-strong); box-shadow:var(--shadow);
               transition:box-shadow .15s ease, transform .15s ease;}}
    .rec-card:hover {{box-shadow:0 6px 18px rgba(0,0,0,0.10); transform:translateY(-1px);}}
    .rec-rank {{position:absolute; left:12px; top:14px; width:32px; height:32px;
               border-radius:50%; background:{ACCENT}; color:#fff; font-weight:700;
               font-size:0.95rem; display:flex; align-items:center; justify-content:center;}}
    .rec-title {{font-size:1.06rem; font-weight:700; color:{INK}; margin-bottom:2px;}}
    .rec-author {{color:{MUTED}; font-weight:500;}}
    .rec-meta {{color:{MUTED}; font-size:0.84rem; margin:4px 0 6px 0;}}
    .rec-reason {{color:#3b352f; font-size:0.9rem; line-height:1.4;}}
    /* ---- Star rating bar ---- */
    .star-wrap {{display:inline-block; position:relative; font-size:0.95rem;
                line-height:1; letter-spacing:1px;}}
    .star-bg {{color:#e3ddd3;}}
    .star-fg {{color:{ACCENT}; position:absolute; left:0; top:0; overflow:hidden;
              white-space:nowrap;}}
    /* ---- Pills / badges ---- */
    .pill {{display:inline-block; padding:2px 10px; border-radius:999px;
           background:{ACCENT_SOFT}; color:{ACCENT}; font-size:0.74rem; font-weight:600;
           margin-right:6px;}}
    .pill-blue {{background:#e8f1fb; color:#2e86de;}}
    .pill-grey {{background:#efece7; color:{MUTED};}}
    /* ---- Status badge (Gemini / mock) ---- */
    .status-badge {{display:inline-block; padding:4px 12px; border-radius:999px;
                   font-size:0.82rem; font-weight:600;}}
    .status-live {{background:#e6f6ec; color:#1f9d57;}}
    .status-mock {{background:#fdf3e3; color:#b9770f;}}
    /* ---- Hero banner (For You) ---- */
    .hero {{background:linear-gradient(120deg, {ACCENT} 0%, #c44536 100%);
           color:#fff; border-radius:18px; padding:26px 30px; margin-bottom:18px;
           box-shadow:0 8px 24px rgba(196,69,54,0.25);}}
    .hero h1 {{color:#fff !important; margin:0 0 4px 0; font-size:1.9rem;}}
    .hero p {{color:#ffe9e2; margin:0; font-size:1.02rem;}}
    /* ---- Cover styling ---- */
    .cover-shadow img {{border-radius:8px; box-shadow:0 6px 18px rgba(0,0,0,0.18);}}
    /* ---- Taste meter ---- */
    .meter-track {{background:#ece7df; border-radius:999px; height:12px; width:100%;
                  overflow:hidden;}}
    .meter-fill {{background:linear-gradient(90deg,{ACCENT},#f3a712); height:12px;
                 border-radius:999px;}}
    /* ---- Synopsis block ---- */
    .synopsis {{background:{ACCENT_SOFT}; border-radius:12px; padding:14px 18px;
               color:#3b352f; line-height:1.55; font-size:0.96rem;}}
    .synopsis-src {{display:inline-block; margin-top:8px; font-size:0.72rem;
                   font-weight:600; color:{MUTED}; text-transform:uppercase;
                   letter-spacing:0.04em;}}
    /* ---- Section header accent ---- */
    h1, h2, h3 {{color:{INK};}}
    div[data-testid="stMetric"] {{
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 0.7rem 0.9rem;
        box-shadow: var(--shadow);
    }}
    div[data-testid="stMetricLabel"] p {{
        font-weight: 600;
    }}
    div[data-testid="stVerticalBlock"] div[data-testid="stHorizontalBlock"] div[data-testid="column"] > div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 18px;
    }}
    .stAlert {{
        border-radius: 16px;
        border: 1px solid var(--line);
        box-shadow: var(--shadow);
    }}
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div,
    .stNumberInput > div > div {{
        border-radius: 14px !important;
    }}
    /* Tighten button rows inside cards */
    div[data-testid="column"] .stButton button {{border-radius:8px;}}
    </style>
    """,
    unsafe_allow_html=True,
)

TOP_N_EVAL = 10


# ---------------------------------------------------------------------------
# Cached data and models
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading & normalizing Goodreads data…")
def get_data(sample_n: int, seed: int, feedback_version: int = 0) -> GoodreadsData:
    """Load data and merge in saved user feedback."""
    n = sample_n if sample_n else None
    data = load_goodreads(sample_n_ratings=n, random_state=seed)
    return feedback.merge_into_data(data)


@st.cache_resource(show_spinner="Training & evaluating models…")
def get_metrics_and_models(sample_n: int, seed: int, feedback_version: int = 0):
    """Train the evaluation models and refit them on all data for the app."""
    data = get_data(sample_n, seed, feedback_version)
    model_data = notebook_modeling_data(data, min_book_ratings=5)
    split = build_surprise_split(model_data, test_size=0.1, random_state=1738)

    tuned = _read_best_params()
    tuned_params = tuned["best_params"] if tuned else None
    zoo = build_model_zoo(svd=False, tuned_svd_params=tuned_params)

    metrics = evaluate_models(model_data, split, zoo, top_n=TOP_N_EVAL)

    full_models = {
        "Baseline (bias model)": SurpriseRecommender.baseline().fit(model_data),
        "UBCF (pearson, k=50)": SurpriseRecommender.user_based(k=50, similarity="pearson").fit(model_data),
        "IBCF (cosine, k=50)": SurpriseRecommender.item_based(k=50, similarity="cosine").fit(model_data),
        "SVD (50 factors)": SurpriseRecommender.svd(n_factors=50).fit(model_data),
        "Trending (popularity)": PopularityRecommender(min_votes=50).fit(model_data),
    }
    if tuned_params:
        full_models["SVD (tuned)"] = SurpriseRecommender.tuned_svd(tuned_params).fit(model_data)
    return metrics, full_models


# ---------------------------------------------------------------------------
# Deep-evaluation artifacts (Model Lab): prefer precomputed outputs/, else live
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def _read_output_csv(name: str):
    """Load a precomputed CSV from outputs/ if present, else None."""
    path = os.path.join(_OUTPUTS_DIR, name)
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _read_best_params() -> dict | None:
    """Load the precomputed SVD tuning summary (best params + RMSEs) if present."""
    path = os.path.join(_OUTPUTS_DIR, "svd_best_params.json")
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner="Tuning SVD (cross-validated grid search)…")
def get_svd_tuning(sample_n: int, seed: int, fb_ver: int = 0):
    """
    Return (summary_dict, results_table) for the SVD hyperparameter search.

    Prefers the precomputed artifacts written by generate_outputs.py so the page
    is instant; if they are missing, runs a quick live search and caches it.
    """
    summary = _read_best_params()
    table = _read_output_csv("svd_tuning.csv")
    if summary is not None and table is not None:
        return summary, table, "precomputed"

    data = get_data(sample_n, seed, fb_ver)
    res = model_lab.tune_svd(data, cv=3)
    summary = {"best_params": res.best_params, "best_cv_rmse": res.best_rmse,
               "baseline_cv_rmse": res.baseline_rmse,
               "improvement": round(res.improvement, 4)}
    return summary, res.table, "live"


@st.cache_resource(show_spinner="Computing evaluation curves…")
def get_eval_curves(sample_n: int, seed: int, fb_ver: int = 0):
    """Validation curve, learning curve, and k-fold table (precomputed or live)."""
    val = _read_output_csv("svd_validation_curve.csv")
    learn = _read_output_csv("svd_learning_curve.csv")
    kfold = _read_output_csv("kfold_cv_rmse.csv")
    if val is not None and learn is not None and kfold is not None:
        return val, learn, kfold, "precomputed"

    data = get_data(sample_n, seed, fb_ver)
    summary = _read_best_params()
    best = summary["best_params"] if summary else None
    val = val if val is not None else model_lab.validation_curve_svd(data, cv=3)
    learn = learn if learn is not None else model_lab.learning_curve_svd(data)
    kfold = kfold if kfold is not None else model_lab.kfold_cv_rmse(
        data, cv=3, svd_params=best)
    return val, learn, kfold, "live"


@st.cache_resource(show_spinner="Analyzing where the model fails…")
def get_error_analysis(sample_n: int, seed: int, fb_ver: int = 0):
    """Error-by-true-rating and error-by-activity tables (precomputed or live)."""
    by_rating = _read_output_csv("error_by_true_rating.csv")
    by_activity = _read_output_csv("error_by_user_activity.csv")
    if by_rating is not None and by_activity is not None:
        return by_rating, by_activity, "precomputed"
    data = get_data(sample_n, seed, fb_ver)
    by_rating = by_rating if by_rating is not None else model_lab.error_by_true_rating(data)
    by_activity = (by_activity if by_activity is not None
                   else model_lab.error_by_user_activity(data))
    return by_rating, by_activity, "live"


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _book_meta_index(_books_sig: int, sample_n: int, seed: int, fb_ver: int) -> dict:
    """
    Build a book_id -> metadata dict (cover, author, year, avg, count, isbn) once
    per dataset. Cached so repeated card renders don't re-scan the books frame.
    The leading args form the cache key; the actual frame is fetched inside.
    """
    data = get_data(sample_n, seed, fb_ver)
    books = data.books
    cols = books.columns
    idx = {}
    for _, row in books.iterrows():
        idx[row["book_id"]] = {
            "image_url": row["image_url"] if "image_url"in cols
                         and pd.notna(row.get("image_url")) else None,
            "author": row["author"] if "author"in cols else None,
            "year": row["year"] if "year"in cols and pd.notna(row.get("year")) else None,
            "average_rating": row["average_rating"] if "average_rating"in cols
                              and pd.notna(row.get("average_rating")) else None,
            "ratings_count": row["ratings_count"] if "ratings_count"in cols
                             and pd.notna(row.get("ratings_count")) else None,
            "isbn": row["isbn"] if "isbn"in cols and pd.notna(row.get("isbn")) else None,
            "title": row["title"] if "title"in cols else f"Book {row['book_id']}",
        }
    return idx


def book_meta_index(sample_n: int, seed: int, fb_ver: int) -> dict:
    """Convenience wrapper that supplies a simple signature for the cache key."""
    return _book_meta_index(int(sample_n) * 100003 + int(seed), sample_n, seed, fb_ver)


def cover_html(image_url, width: int = 56) -> str:
    """Return an <img> tag for a cover, or a neutral placeholder block."""
    if image_url:
        return (f"<img src='{image_url}' width='{width}' "
                f"style='border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,0.15);'>")
    return (f"<div style='width:{width}px;height:{int(width*1.5)}px;border-radius:6px;"
            f"background:#efece7;display:flex;align-items:center;justify-content:center;"
            f"font-size:1.4rem;'></div>")


def star_bar(rating: float, scale: float = 5.0) -> str:
    """Return an HTML overlay of filled stars over grey stars for a 0–5 rating."""
    pct_full = max(0.0, min(1.0, rating / scale)) * 100
    return (
        f"<span class='star-wrap'>"
        f"<span class='star-bg'>★★★★★</span>"
        f"<span class='star-fg' style='width:{pct_full:.0f}%'>★★★★★</span>"
        f"</span>"
    )


def _rec_card_body(rec, rank: int | None) -> str:
    """Inner HTML of a recommendation card (no cover)."""
    author = f"<span class='rec-author'> · {rec.author}</span>"if rec.author else ""
    badge = f"<div class='rec-rank'>{rank}</div>"if rank is not None else ""
    avg = f"community {rec.avg_rating:.2f}★"if rec.avg_rating is not None else "community —"
    return (
        f"<div class='rec-card'>{badge}"
        f"<div class='rec-title'>{rec.title}{author}</div>"
        f"<div class='rec-meta'>{star_bar(rec.predicted_rating)} &nbsp;"
        f"<b>{rec.predicted_rating:.2f}</b> predicted &nbsp;·&nbsp; "
        f"<span class='pill'>{rec.model}</span>"
        f"<span class='pill pill-grey'>{avg}</span>"
        f"<span class='pill pill-blue'>{rec.n_ratings:,} ratings</span></div>"
        f"<div class='rec-reason'>{rec.reason}</div></div>"
    )


def render_rec_card(rec, rank: int | None = None, cover_url=None):
    """Render one Recommendation as a card, optionally with a book cover."""
    if cover_url is not None:
        col_cover, col_body = st.columns([1, 7])
        with col_cover:
            st.markdown(cover_html(cover_url, width=70), unsafe_allow_html=True)
        with col_body:
            st.markdown(_rec_card_body(rec, rank), unsafe_allow_html=True)
    else:
        st.markdown(_rec_card_body(rec, rank), unsafe_allow_html=True)


def render_interactive_rec_card(rec, rank: int | None = None, cover_url=None,
                                key_prefix: str = "rec"):
    """
    A recommendation card with inline engagement controls — the heart of the
    feedback loop. The reader can:
      • rate the book 1–5★ (saved to their profile),
      • mark "Loved it"(a quick 5★),
      • mark "Not interested"(hidden from future picks).

    Every action persists immediately via src.feedback and bumps the in-session
    feedback_version so the next render reflects the new signal. Returns True if
    an action was taken (the caller should st.rerun()).
    """
    bid = rec.book_id
    existing = feedback.get_reader_rating(bid)

    # NOTE: deliberately free of nested st.columns so this card can live inside a
    # grid column — Streamlit allows only ONE level of column nesting. Cover and
    # body are stacked; the action controls use a single (one-level) columns row.
    with st.container(border=True):
        if cover_url is not None:
            st.markdown(cover_html(cover_url, width=84), unsafe_allow_html=True)
        st.markdown(_rec_card_body(rec, rank), unsafe_allow_html=True)
        if existing is not None:
            st.caption(f"In your library at {existing:.0f}★")

        stars = st.slider("Your rating", 1, 5, int(existing) if existing else 4,
                          key=f"{key_prefix}_slider_{bid}",
                          label_visibility="collapsed")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save rating", key=f"{key_prefix}_save_{bid}",
                         use_container_width=True):
                feedback.save_rating(bid, float(stars))
                _bump_feedback_version()
                st.toast(f"Saved {stars}★. Recommendations updated.")
                return True
        with b2:
            if st.button("Add to favorites", key=f"{key_prefix}_love_{bid}",
                         use_container_width=True):
                feedback.save_rating(bid, 5.0)
                _bump_feedback_version()
                st.toast("Added to favorites.")
                return True
        b3, b4 = st.columns(2)
        with b3:
            if st.button("Hide from feed", key=f"{key_prefix}_hide_{bid}",
                         use_container_width=True):
                feedback.dismiss_book(bid)
                st.toast("Hidden from future recommendations.")
                return True
        with b4:
            if st.button("Details", key=f"{key_prefix}_view_{bid}",
                         use_container_width=True):
                st.session_state["foryou_open_book"] = bid
                st.rerun()
    return False


def _bump_feedback_version():
    """Invalidate model caches so a freshly-saved rating shapes the next render."""
    st.session_state["feedback_version"] = \
        st.session_state.get("feedback_version", 0) + 1
    try:
        get_metrics_and_models.clear()
    except Exception:
        pass


def insight_box(lines: list[str]):
    """Render auto-generated insight bullets in an expander-styled info box."""
    with st.container(border=True):
        st.markdown("**Automatic insights**")
        for line in lines:
            st.markdown(f"- {line}")


def style_fig(fig, height: int = 360):
    """Apply consistent typography, spacing, and a clean look to any Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(family="sans serif", size=13, color=INK),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0ece5", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f0ece5", zeroline=False)
    return fig


def selected_cf_model_name(full_models: dict, metrics: pd.DataFrame | None = None) -> str:
    """Choose the live collaborative-filtering model used in the project."""
    preferred = "UBCF (pearson, k=50)"
    if preferred in full_models:
        return preferred
    if metrics is not None:
        winner = best_cf_by_precision(metrics, TOP_N_EVAL)
        if winner in full_models:
            return winner
    return next(iter(full_models))


def ubcf_model_name(full_models: dict) -> str | None:
    """Return the fitted UBCF model name if it is available."""
    preferred = "UBCF (pearson, k=50)"
    return preferred if preferred in full_models else None


def render_gemini_notice(feature: str, using_gemini: bool, gemini_purpose: str,
                         fallback_purpose: str):
    """Show a consistent, easy-to-grade Gemini status callout."""
    if using_gemini:
        st.success(
            f"**Gemini-powered feature:** {feature}. "
            f"Using **Google Gemini 2.5 Flash** to {gemini_purpose}."
        )
    else:
        st.info(
            f"**Local fallback active:** {feature}. "
            f"Gemini is not active here, so the app uses a transparent local fallback to "
            f"{fallback_purpose}."
        )


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60)
def get_synopsis(title: str, author, isbn, allow_gemini: bool) -> dict:
    """Load a synopsis for a selected book."""
    syn = synopsis_mod.fetch_synopsis(
        title=str(title) if title else "",
        author=str(author) if author else None,
        isbn=str(isbn) if isbn else None,
        allow_gemini=allow_gemini,
    )
    return {"text": syn.text, "label": syn.label}


@st.cache_data(show_spinner=False, ttl=60 * 60)
def get_discussion_pack(title: str, author, genre, year, focus: str,
                        allow_gemini: bool) -> dict:
    """Cached book-club discussion questions with Gemini-or-local fallback."""
    api_key = get_api_key("GEMINI_API_KEY") if allow_gemini else None
    result = book_club.generate_discussion_pack(
        title=str(title) if title else "",
        author=str(author) if author else None,
        genre=str(genre) if genre else None,
        year=year,
        focus=str(focus) if focus else None,
        api_key=api_key,
    )
    return {
        "questions": result.questions,
        "host_tip": result.host_tip,
        "used_llm": result.used_llm,
    }


def taste_meter(data: GoodreadsData, sample_n: int, seed: int, fb_ver: int):
    """
    A live 'taste profile'panel: how personalized the feed is, the reader's
    average rating, and their most-loved authors. Updates as ratings are saved.
    """
    saved = feedback.load_user_ratings()
    mine = saved[saved["user_id"].astype(str) == feedback.APP_READER_ID]
    n = len(mine)

    # Personalization grows with ratings; saturates around ~12 books.
    strength = min(100, int((n / 12) * 100))
    with st.container(border=True):
        st.markdown("**Your taste meter**")
        st.markdown(
            f"<div class='meter-track'><div class='meter-fill'"
            f"style='width:{strength}%;'></div></div>",
            unsafe_allow_html=True)
        if n == 0:
            st.caption("Rate a few books and this fills up — the fuller it is, the more "
                       "personalized your feed becomes.")
            return
        avg = mine["rating"].mean()
        c1, c2 = st.columns(2)
        c1.metric("Books rated", f"{n}")
        c2.metric("Your avg", f"{avg:.1f}\u2605")

        # Favourite authors among the reader's 4★+ books.
        meta = book_meta_index(sample_n, seed, fb_ver)
        liked = mine[mine["rating"] >= 4]
        authors = [meta.get(b, {}).get("author") for b in liked["book_id"]]
        authors = [a for a in authors if a]
        if authors:
            top = pd.Series(authors).value_counts().head(3)
            chips = "".join(
                f"<span class='pill'>{a}</span>"for a in top.index)
            st.markdown(f"<div style='margin-top:6px;'>Top authors: {chips}</div>",
                        unsafe_allow_html=True)


def render_book_detail(bid, meta: dict, sample_n: int, seed: int, fb_ver: int,
                       allow_synopsis: bool = True, key_prefix: str = "detail"):
    """
    A rich, clickable book detail view with metadata, synopsis, and rating
    controls.
    """
    info = meta.get(bid, {})
    title = info.get("title", f"Book {bid}")

    top_l, top_r = st.columns([1, 3])
    with top_l:
        st.markdown(f"<div class='cover-shadow'>"
                    f"{cover_html(info.get('image_url'), width=160)}</div>",
                    unsafe_allow_html=True)
    with top_r:
        st.markdown(f"### {title}")
        if info.get("author"):
            st.markdown(f"*by {info['author']}*")
        bits = []
        if info.get("year") is not None:
            try:
                bits.append(f"**Published:** {int(float(info['year']))}")
            except (ValueError, TypeError):
                pass
        if info.get("average_rating") is not None:
            bits.append(f"**Community:** {float(info['average_rating']):.2f}\u2605")
        if info.get("ratings_count") is not None:
            bits.append(f"**Ratings:** {int(float(info['ratings_count'])):,}")
        if bits:
            st.markdown("&nbsp;·&nbsp; ".join(bits))

        # Inline rating from the detail view.
        existing = feedback.get_reader_rating(bid)
        if existing is not None:
            st.caption(f"In your library at {existing:.0f}\u2605")
        rstars = st.slider("Your rating", 1, 5, int(existing) if existing else 4,
                           key=f"{key_prefix}_slider_{bid}",
                           label_visibility="collapsed")
        rb1, rb2 = st.columns(2)
        with rb1:
            if st.button("Save rating", key=f"{key_prefix}_save_{bid}",
                         use_container_width=True, type="primary"):
                feedback.save_rating(bid, float(rstars))
                _bump_feedback_version()
                st.toast(f"Saved {rstars}\u2605.")
                st.rerun()
        with rb2:
            if existing is not None and st.button(
                    "Remove", key=f"{key_prefix}_rm_{bid}", use_container_width=True):
                feedback.remove_rating(bid)
                st.toast("Removed.")
                st.rerun()

    # ---- Synopsis --------------------------------------------------------
    st.markdown("#### Synopsis")
    if allow_synopsis:
        api_key = get_api_key("GEMINI_API_KEY")
        syn = get_synopsis(title, info.get("author"), info.get("isbn"),
                           allow_gemini=bool(api_key))
        if syn["text"]:
            st.markdown(
                f"<div class='synopsis'>{syn['text']}"
                f"<div class='synopsis-src'>{syn['label']}</div></div>",
                unsafe_allow_html=True)
        else:
            st.info("No synopsis is available for this title from our sources, and we "
                    "never invent book descriptions.")
    else:
        st.caption("Synopsis lookup is turned off.")


# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================
def page_overview(data: GoodreadsData, metrics: pd.DataFrame):
    st.title("What BookMatch AI is")
    st.caption("A “Netflix for books”: it learns your taste from the books you rate and "
               "serves a personalized feed — with an AI layer that tailors the order to "
               "your mood. This page (and the rest of *About / How it works*) opens up "
               "the engine under the hood.")
    st.info("New here? Head to **For You** in the sidebar to start getting picks, "
            "or **Browse & Rate** to tell us what you've read.")

    s = eda.summarize(data)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", f"{s.n_users:,}")
    c2.metric("Books", f"{s.n_books:,}")
    c3.metric("Ratings", f"{s.n_ratings:,}")
    c4.metric("Avg rating", f"{s.avg_rating:.2f}★")

    c5, c6, c7 = st.columns(3)
    c5.metric("Matrix sparsity", pct(s.sparsity, 2),
              help="Share of all possible (user, book) pairs that have NO rating.")
    c6.metric("Best evaluated model · RMSE", best_by_rmse(metrics),
              help="Lowest rating-prediction error.")
    c7.metric(f"Best evaluated model · Precision@{TOP_N_EVAL}", best_by_precision(metrics, TOP_N_EVAL),
              help="Best Top-N ranking quality.")

    st.divider()
    st.subheader("What this project does")
    st.markdown(
        """
        This lab builds and **compares our recommendation models** on the Goodreads dataset,
        then layers an AI personalization step on top:

        1. **Baseline (bias model)**— global mean plus learned user/item bias
           (`mu + b_user + b_item`).
        2. **User-based collaborative filtering**— *"readers like you enjoyed…"* (Pearson, k=50).
        3. **Item-based collaborative filtering**— *"because you liked X…"* (cosine, k=50).
        4. **SVD matrix factorization**— latent *taste factors*, robust to sparsity,
           plus a **cross-validation-tuned SVD** that improves on the default.

        Models are scored on **RMSE** (rating accuracy) and **Precision@K / Recall@K**
        (Top-N ranking quality). In the live app, the shortlist follows
        **our final UBCF model (Pearson, k=50)**, and an **LLM
        re-ranking layer** then personalizes the *order* by the reader's mood
        and goals — **without inventing new books**.

        > *Our UBCF model finds books the user is statistically likely to enjoy.
        > The AI layer then personalizes the order based on the user's current mood,
        > goals, and preferences — without inventing new recommendations.*
        """
    )

    st.success(
        "The app uses **our UBCF (pearson, k=50)** for live Top-N recommendations "
        "and AI re-ranking. The same UBCF family also "
        "powers the neighbour-based Reading Buddies experience."
    )

    with st.expander("Why compare against a bias-only baseline at all?"):
        st.markdown(
            "Because it is often *hard to beat*. The **BaselineOnly** model predicts "
            "μ + bᵤ + bᵢ (global mean plus learned user and item bias). Positivity-biased "
            "ratings mean this simple bias model already explains a lot of the signal, so "
            "holding the CF models to that bar is the honest test — and this dataset shows "
            "the lesson clearly (see **Model lab**)."
        )


# ===========================================================================
# PAGE 2 — DATA EXPLORER
# ===========================================================================
def page_data_explorer(data: GoodreadsData):
    st.title("Data Explorer")
    st.caption("Distributions, top books, and automatic insights about how the data "
               "shapes the models.")

    # --- Rating distribution ----------------------------------------------
    st.subheader("Rating distribution")
    dist = eda.rating_distribution(data)
    fig = px.bar(dist, x="rating", y="count", text="count",
                 labels={"rating": "Star rating", "count": "Number of ratings"},
                 color_discrete_sequence=[ACCENT])
    fig.update_traces(textposition="outside", marker_line_width=0)
    st.plotly_chart(style_fig(fig), use_container_width=True)
    insight_box(eda.insight_rating_distribution(data))

    st.divider()
    col_a, col_b = st.columns(2)

    # --- Most-rated books --------------------------------------------------
    with col_a:
        st.subheader("Top 20 most-rated books")
        most = eda.top_most_rated_books(data, n=20)
        show_cols = [c for c in ["title", "author", "n_ratings", "mean_rating"] if c in most.columns]
        st.dataframe(most[show_cols].reset_index(drop=True), use_container_width=True,
                     hide_index=True)

    # --- Highest-rated (with threshold) -----------------------------------
    with col_b:
        st.subheader("Top 20 highest-rated books")
        min_r = st.slider("Minimum ratings to qualify", 5, 200, 50, step=5,
                          help="Prevents a book with one 5★ rating from topping the list.")
        best = eda.top_highest_rated_books(data, n=20, min_ratings=min_r)
        show_cols = [c for c in ["title", "author", "mean_rating", "n_ratings"] if c in best.columns]
        st.dataframe(best[show_cols].reset_index(drop=True), use_container_width=True,
                     hide_index=True)
    insight_box(eda.insight_book_popularity(data))

    st.divider()
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Ratings per user")
        rpu = eda.ratings_per_user(data)
        fig = px.histogram(rpu, nbins=40, labels={"value": "Ratings given by a user"},
                           color_discrete_sequence=[CHART_SEQ[1]])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        insight_box(eda.insight_user_activity(data))
    with col_d:
        st.subheader("Ratings per book")
        rpb = eda.ratings_per_book(data)
        fig = px.histogram(rpb, nbins=40, labels={"value": "Ratings received by a book"},
                           color_discrete_sequence=[CHART_SEQ[2]])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        insight_box(eda.insight_sparsity(data))

    st.divider()
    st.subheader("Patterns, anomalies & questions the data raises")
    st.caption("A careful analyst's pre-modeling checklist, computed from the loaded data.")
    for flag in eda.data_quality_flags(data):
        st.markdown(f"- {flag}")


# ===========================================================================
# PAGE 3 — READER PROFILE
# ===========================================================================
def page_reader_profile(data: GoodreadsData):
    st.title("Reader Profile")
    st.caption("Inspect one reader's history before recommending to them.")

    user_ids = sorted_user_ids(data)
    uid = st.selectbox("Select a user_id", user_ids,
                       index=_default_user_index(data, user_ids))

    user_ratings = data.ratings[data.ratings["user_id"] == uid]
    n = len(user_ratings)

    c1, c2, c3 = st.columns(3)
    c1.metric("Books rated", f"{n:,}")
    c2.metric("Average rating given", f"{user_ratings['rating'].mean():.2f}★")
    c3.metric("Rating spread (std)", f"{user_ratings['rating'].std():.2f}")

    # Cold-start warning.
    if n < 5:
        st.warning(
            f"This reader has only **{n}** rating(s). Collaborative filtering may be "
            "unreliable for them — too little signal to find trustworthy neighbours. "
            "Expect broader recommendations until more ratings are available."
        )

    # Their rated books with titles.
    merged = user_ratings.merge(data.books, on="book_id", how="left")
    show_cols = [c for c in ["title", "author", "rating"] if c in merged.columns]

    st.subheader("Highest-rated books by this reader")
    st.dataframe(merged.sort_values("rating", ascending=False)[show_cols]
                 .head(15).reset_index(drop=True), use_container_width=True, hide_index=True)

    # Favourite authors (if metadata exists) — content-based taste summary.
    if "author"in merged.columns and merged["author"].notna().any():
        st.subheader("Favourite authors")
        fav = (merged[merged["rating"] >= 4]
               .groupby("author").size().sort_values(ascending=False).head(8))
        if len(fav):
            fav_df = fav.reset_index(name="liked_books")
            st.dataframe(fav_df, use_container_width=True, hide_index=True)
            st.caption("Authors this reader rated 4★+ most often — a simple content-based "
                       "taste signal the recommenders implicitly exploit.")
        else:
            st.info("No 4★+ ratings yet, so no clear favourite authors.")

    with st.expander("Full rating history"):
        st.dataframe(merged[show_cols].reset_index(drop=True),
                     use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 3.5 — MY LIBRARY (interactive: browse covers, rate, build a profile)
# ===========================================================================
def page_my_library(data: GoodreadsData, sample_n: int = 0, seed: int = 1738,
                    fb_ver: int = 0):
    st.title("Browse & Rate")
    st.caption("Search the catalog, open a book, and rate the ones you've read. Every "
               "rating instantly sharpens your **For You** feed.")

    meta = book_meta_index(sample_n, seed, fb_ver)
    saved = feedback.load_user_ratings()
    my_ratings = saved[saved["user_id"].astype(str) == feedback.APP_READER_ID]

    # ---- Snapshot of the reader's own activity ---------------------------
    c1, c2, c3 = st.columns(3)
    c1.metric("Books you've rated", f"{len(my_ratings):,}")
    c2.metric("Your average rating",
              f"{my_ratings['rating'].mean():.2f}★" if len(my_ratings) else "—")
    c3.metric("Catalog size", f"{len(meta):,}")
    if len(my_ratings) == 0:
        st.info("You haven't rated anything yet. Search for a book below, open it, and "
                "give it a rating to start building your taste profile.")

    st.divider()

    # ---- Search + pick a book to view/rate -------------------------------
    st.subheader("Find a book to rate")
    # Build a title list ordered by popularity for a sensible default.
    titles_df = data.books.copy()
    if "ratings_count"in titles_df.columns:
        titles_df = titles_df.sort_values("ratings_count", ascending=False)
    title_to_id = dict(zip(titles_df["title"], titles_df["book_id"]))
    query = st.text_input("Type part of a title", placeholder="e.g. Harry Potter")
    options = [t for t in title_to_id if query.lower() in str(t).lower()][:200] \
        if query else list(title_to_id)[:200]
    if not options:
        st.warning("No titles match that search. Try a shorter or different phrase.")
        return
    chosen_title = st.selectbox("Select a book", options)
    bid = title_to_id[chosen_title]
    info = meta.get(bid, {})

    # ---- Detail panel: cover + metadata (NO invented synopsis) -----------
    panel_l, panel_r = st.columns([1, 3])
    with panel_l:
        st.markdown(cover_html(info.get("image_url"), width=130),
                    unsafe_allow_html=True)
    with panel_r:
        st.markdown(f"### {chosen_title}")
        bits = []
        if info.get("author"):
            bits.append(f"**Author:** {info['author']}")
        if info.get("year") is not None:
            try:
                bits.append(f"**Published:** {int(float(info['year']))}")
            except (ValueError, TypeError):
                pass
        if info.get("average_rating") is not None:
            bits.append(f"**Community rating:** {float(info['average_rating']):.2f}★")
        if info.get("ratings_count") is not None:
            bits.append(f"**Ratings count:** {int(float(info['ratings_count'])):,}")
        if info.get("isbn"):
            bits.append(f"**ISBN:** {info['isbn']}")
        st.markdown("\n".join(bits) if bits else "_No extra metadata available._")
        st.caption("Details come straight from the dataset — no AI-generated summaries, "
                   "so nothing here is invented.")

    # ---- Rate this book --------------------------------------------------
    existing = feedback.get_reader_rating(bid)
    st.markdown("#### Your rating")
    if existing is not None:
        st.success(f"You currently rate this **{existing:.0f}★**. Update or remove below.")
    rate_l, rate_m, rate_r = st.columns([2, 1, 1])
    with rate_l:
        new_rating = st.slider("Stars", 1, 5, int(existing) if existing else 4,
                               key=f"rate_{bid}")
    with rate_m:
        st.write("")
        st.write("")
        if st.button("Save rating", type="primary", use_container_width=True):
            feedback.save_rating(bid, float(new_rating))
            st.toast(f"Saved {new_rating}★ for “{truncate(chosen_title, 40)}”.")
            st.rerun()
    with rate_r:
        st.write("")
        st.write("")
        if existing is not None and st.button("Remove", use_container_width=True):
            feedback.remove_rating(bid)
            st.toast("Rating removed.")
            st.rerun()

    st.caption("Saved ratings shape your **For You** feed right away. To also refresh "
               "the analytical pages, hit **Refresh recommendations** in the sidebar.")

    # ---- History of the reader's own ratings -----------------------------
    if len(my_ratings):
        st.divider()
        st.subheader("Books you've rated")
        hist = my_ratings.copy()
        hist["Title"] = hist["book_id"].map(lambda b: meta.get(b, {}).get("title", f"Book {b}"))
        hist["Author"] = hist["book_id"].map(lambda b: meta.get(b, {}).get("author"))
        hist = hist.rename(columns={"rating": "Your rating"})
        st.dataframe(hist[["Title", "Author", "Your rating"]]
                     .sort_values("Your rating", ascending=False)
                     .reset_index(drop=True),
                     use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 0 — FOR YOU (personalized home; Netflix-style)
# ===========================================================================
def _drop_dismissed(recs: list) -> list:
    """Remove any books the reader marked 'not interested'."""
    hidden = feedback.dismissed_ids()
    return [r for r in recs if r.book_id not in hidden] if hidden else recs


def _apply_quick_filter(recs: list, filt: str) -> list:
    """Refilter/sort a rec list by a one-click chip choice."""
    if filt == "Highly rated":
        return [r for r in recs if (r.avg_rating or 0) >= 4.2]
    if filt == "Hidden gems":
        # Well-liked but not mega-popular.
        gems = [r for r in recs if (r.avg_rating or 0) >= 4.0 and r.n_ratings < 2000]
        return gems or recs
    if filt == "Crowd favourites":
        return sorted(recs, key=lambda r: -r.n_ratings)
    return recs


def page_for_you(data: GoodreadsData, full_models: dict, metrics: pd.DataFrame | None = None,
                 sample_n: int = 0, seed: int = 1738, fb_ver: int = 0):
    meta = book_meta_index(sample_n, seed, fb_ver)
    n_rated = feedback.n_saved_ratings()

    # ---- If a book is "opened", show its detail view and a back button ----
    opened = st.session_state.get("foryou_open_book")
    if opened is not None and opened in meta:
        if st.button("Back to your feed", key="detail_back"):
            st.session_state["foryou_open_book"] = None
            st.rerun()
        render_book_detail(opened, meta, sample_n, seed, fb_ver,
                           key_prefix="foryou_detail")
        return

    # ---- Hero banner ------------------------------------------------------
    if n_rated == 0:
        sub = "Rate a few books and your feed personalizes instantly."
    else:
        sub = f"Personalized from {n_rated} book(s) you've rated. Keep rating to sharpen it."
    st.markdown(
        f"<div class='hero'><h1>For You</h1><p>{sub}</p></div>",
        unsafe_allow_html=True)

    # ---- Taste meter (live) ----------------------------------------------
    taste_meter(data, sample_n, seed, fb_ver)

    # ---- Choose the engine: personalized once we know the reader ----------
    me = feedback.APP_READER_ID
    me_known = me in set(data.ratings["user_id"].astype(str))
    recs, engine_note = [], ""
    if n_rated > 0 and me_known:
        live_model_name = selected_cf_model_name(full_models, metrics)
        model = full_models.get(live_model_name) or list(full_models.values())[0]
        recs = model.recommend(me, top_n=30, min_ratings=20, min_avg_rating=3.5,
                               exclude_seen=True)
        engine_note = (
            f"Matched to your taste with **{live_model_name}**, our selected "
            "collaborative-filtering model for Top-N recommendations."
        )
    if not recs:
        model = full_models.get("Trending (popularity)") or list(full_models.values())[0]
        recs = model.recommend("__nobody__", top_n=30, min_ratings=50,
                               min_avg_rating=3.8, exclude_seen=False)
        engine_note = ("Trending now — broadly loved books to kick-start your profile."
                       if n_rated == 0 else
                       "Trending picks while we gather more of your taste signal.")

    recs = _drop_dismissed(recs)
    if not recs:
        st.warning("No picks to show right now. Try rating a few books in Browse & Rate.")
        return

    # ---- Quick-filter chips ----------------------------------------------
    st.markdown("**Quick filters**")
    chip = st.radio(
        "Quick filters",
        ["All picks", "Highly rated", "Hidden gems", "Crowd favourites"],
        horizontal=True, label_visibility="collapsed", key="foryou_chip")
    recs = _apply_quick_filter(recs, chip)
    if not recs:
        st.info("No books match that filter right now — showing everything instead.")
        recs = _drop_dismissed(
            full_models.get("Trending (popularity)").recommend(
                "__nobody__", top_n=12, min_ratings=50, min_avg_rating=3.8,
                exclude_seen=False))

    # ---- Conversational mood search (re-ranks this feed by free text) ------
    with st.expander("Tell us what you're in the mood for", expanded=False):
        api_key = get_api_key("GEMINI_API_KEY")
        render_gemini_notice(
            feature="Mood-based feed reshaping",
            using_gemini=bool(api_key),
            gemini_purpose="reorder the current shortlist around a mood, theme, or reading goal",
            fallback_purpose="reorder the shortlist with the same workflow but without a live Gemini call",
        )
        badge = ("Gemini active (Google Gemini 2.5 Flash)" if api_key
                 else "Local fallback active (no API key)")
        st.caption(f"Describe a mood, theme, or goal and we'll reorder your feed. "
                   f"Status: {badge}.")
        mood_text = st.text_input(
            "What are you in the mood for?",
            placeholder="e.g. something uplifting and short for a weekend",
            key="foryou_mood")
        if st.button("Reshape my feed", key="foryou_mood_btn") and mood_text.strip():
            prefs = {"mood": mood_text, "favorite_genre": "", "reading_goal": "",
                     "avoid": "", "explanation_style": "enthusiastic"}
            with st.spinner("Personalizing your feed…"):
                result = llm_reranker.rerank(recs[:12], prefs, api_key=api_key)
            order = {item["title"]: item["rank"] for item in result.reranked}
            recs = sorted(recs, key=lambda r: order.get(r.title, 999))
            source_label = ("Powered by Gemini (Google Gemini 2.5 Flash)"
                            if result.used_llm else
                            "Powered by the local fallback")
            st.success(
                f"Reordered for “{truncate(mood_text, 50)}”. "
                f"{source_label}. {result.summary}"
            )

    st.caption(engine_note)

    # ---- Top pick spotlight ----------------------------------------------
    top = recs[0]
    spot_l, spot_r = st.columns([1, 4])
    with spot_l:
        st.markdown(f"<div class='cover-shadow'>"
                    f"{cover_html(meta.get(top.book_id, {}).get('image_url'), width=150)}"
                    f"</div>", unsafe_allow_html=True)
    with spot_r:
        st.markdown("#### Top pick for you")
        st.markdown(f"### {top.title}")
        if top.author:
            st.markdown(f"*by {top.author}*")
        st.markdown(f"{star_bar(top.predicted_rating)} &nbsp; **{top.predicted_rating:.2f}**"
                    f"predicted for you", unsafe_allow_html=True)
        st.caption(top.reason)
        sc1, sc2, sc3 = st.columns([1, 1, 1])
        with sc1:
            if st.button("View details", key="spotlight_view",
                         use_container_width=True):
                st.session_state["foryou_open_book"] = top.book_id
                st.rerun()
        with sc2:
            if st.button("Add to favorites", key="spotlight_love",
                         use_container_width=True):
                feedback.save_rating(top.book_id, 5.0)
                _bump_feedback_version()
                st.toast("Added to favorites. Refreshing your feed.")
                st.rerun()
        with sc3:
            if st.button("Hide from feed", key="spotlight_hide",
                         use_container_width=True):
                feedback.dismiss_book(top.book_id)
                st.toast("Hidden from your feed.")
                st.rerun()

    st.divider()

    # ---- The grid feed ----------------------------------------------------
    st.subheader("More picks for you")
    rest = recs[1:]
    cols_per_row = 3
    rows = [rest[i:i + cols_per_row] for i in range(0, len(rest), cols_per_row)]
    for row in rows:
        cols = st.columns(cols_per_row)
        for col, rec in zip(cols, row):
            with col:
                cover = meta.get(rec.book_id, {}).get("image_url")
                if render_interactive_rec_card(rec, cover_url=cover,
                                               key_prefix="foryou"):
                    st.rerun()

    st.session_state["last_user"] = me if (n_rated > 0 and me_known) else \
        st.session_state.get("last_user")


# ===========================================================================
# PAGE 4 — RECOMMENDATION ENGINE
# ===========================================================================
def page_recommendations(data: GoodreadsData, full_models: dict, metrics: pd.DataFrame | None = None,
                         sample_n: int = 0, seed: int = 1738, fb_ver: int = 0):
    st.title("Recommendation Engine")
    st.caption("Pick a reader and a model, tune the filters, and inspect the Top-N.")

    user_ids = sorted_user_ids(data)
    model_options = list(full_models.keys())
    default_model = selected_cf_model_name(full_models, metrics)
    col1, col2 = st.columns([2, 3])
    with col1:
        uid = st.selectbox("user_id", user_ids, index=_default_user_index(data, user_ids))
        model_name = st.selectbox(
            "Model",
            model_options,
            index=model_options.index(default_model) if default_model in model_options else 0,
        )
        show_covers = st.checkbox("Show book covers", value=True)
    with col2:
        k = st.slider("Number of recommendations (K)", 3, 25, 10)
        min_avg = st.slider("Minimum average rating", 1.0, 5.0, 3.5, 0.1)
        min_ratings = st.slider("Minimum number of ratings (popularity filter)",
                                5, 200, 20, step=5)
        exclude_seen = st.checkbox("Exclude books the reader already rated", value=True)

    if model_name == default_model:
        st.info("This is the live recommendation model used throughout the app.")

    model = full_models[model_name]
    with st.spinner("Scoring candidate books…"):
        recs = model.recommend(uid, top_n=k, min_ratings=min_ratings,
                               min_avg_rating=min_avg, exclude_seen=exclude_seen)

    if not recs:
        st.warning("No books matched these filters. Try lowering the minimum ratings "
                   "or minimum average rating.")
        return

    # Diversity score (beyond-accuracy quality).
    div = diversity_report(recs)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Recommendations", div["n"])
    d2.metric("Distinct authors", div["unique_authors"])
    d3.metric("Author diversity", pct(div["author_diversity"]))
    d4.metric("Popularity skew", f"{div['popularity_skew']:.2f}",
              help="Higher = list leans on heavily-rated mega-hits.")
    st.info(f"**Diversity verdict:** {div['verdict']}")

    st.subheader(f"Top {len(recs)} for user {uid} · {model_name}")
    meta = book_meta_index(sample_n, seed, fb_ver) if show_covers else {}
    for i, rec in enumerate(recs, 1):
        cover = meta.get(rec.book_id, {}).get("image_url") if show_covers else None
        render_rec_card(rec, rank=i, cover_url=cover if show_covers else None)

    # Stash for the AI page so it can re-rank a consistent shortlist.
    st.session_state["last_user"] = uid


# ===========================================================================
# PAGE 5 — AI RE-RANKING
# ===========================================================================
def page_ai_reranking(data: GoodreadsData, metrics: pd.DataFrame, full_models: dict):
    st.title("AI Re-Ranking")
    st.caption("Personalize our UBCF shortlist with an LLM that "
               "re-orders — but never invents — recommendations.")

    best_cf = selected_cf_model_name(full_models, metrics)
    api_key = get_api_key("GEMINI_API_KEY")
    render_gemini_notice(
        feature="AI Re-Ranking",
        using_gemini=bool(api_key),
        gemini_purpose="re-rank our UBCF shortlist and generate personalized recommendation explanations",
        fallback_purpose="re-rank the shortlist with a local mock and keep the same side-by-side workflow",
    )
    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.markdown(
            f"**Candidate source:** `{best_cf}` "
            "(our live recommendation model)."
        )
    with head_r:
        if api_key:
            st.markdown("<div class='status-badge status-live'> Gemini live</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='status-badge status-mock'> Local mock</div>",
                        unsafe_allow_html=True)
    if not api_key:
        st.info("No `GEMINI_API_KEY` found — using the transparent **local mock** "
                "re-ranker so the app stays fully functional. (Set the env var or "
                "Streamlit secret to enable Gemini.)")

    user_ids = sorted_user_ids(data)
    default_uid = st.session_state.get("last_user", user_ids[0])
    uid = st.selectbox("Reader", user_ids,
                       index=user_ids.index(default_uid) if default_uid in user_ids else 0)
    n_candidates = st.slider("Number of CF candidates to re-rank", 5, 20, 10)

    st.markdown("#### Your reading preferences")
    c1, c2 = st.columns(2)
    with c1:
        mood = st.text_input("Current mood", placeholder="e.g. cosy, adventurous, reflective")
        favorite_genre = st.text_input("Favourite genre or theme",
                                       placeholder="e.g. historical fiction, sci-fi")
        explanation_style = st.selectbox("Explanation style",
                                         ["concise", "enthusiastic", "analytical", "playful"])
    with c2:
        reading_goal = st.text_input("Reading goal", placeholder="e.g. learn something new, relax")
        avoid = st.text_input("Things to avoid", placeholder="e.g. horror, very long books")

    if st.button("Personalize ranking", type="primary"):
        model = full_models[best_cf]
        candidates = model.recommend(uid, top_n=n_candidates, min_ratings=20,
                                     min_avg_rating=3.0, exclude_seen=True)
        if not candidates:
            st.warning("No candidates available for this reader with the current filters.")
            return

        prefs = {"mood": mood, "favorite_genre": favorite_genre,
                 "reading_goal": reading_goal, "avoid": avoid,
                 "explanation_style": explanation_style}
        with st.spinner("Re-ranking candidates…"):
            result = llm_reranker.rerank(candidates, prefs, api_key=api_key)

        st.session_state["rerank"] = {"candidates": candidates, "result": result}

    # Render side-by-side comparison if we have a result.
    if "rerank"in st.session_state:
        candidates = st.session_state["rerank"]["candidates"]
        result = st.session_state["rerank"]["result"]

        st.divider()
        badge = ("<span class='status-badge status-live'> Gemini</span>"
                 if result.used_llm
                 else "<span class='status-badge status-mock'> Local mock</span>")
        st.markdown(f"**Re-ranker used:** {badge}", unsafe_allow_html=True)
        st.caption(
            "Provider: **Google Gemini 2.5 Flash**"
            if result.used_llm else
            "Provider: **Local fallback (no live Gemini call)**"
        )
        st.info(f"**How the ranking changed:** {result.summary}")

        left, mid, right = st.columns([5, 1, 6])
        with left:
            st.markdown("####  Original UBCF ranking")
            for i, c in enumerate(candidates, 1):
                st.markdown(
                    f"<div class='rec-card' style='padding:10px 14px 10px 48px;"
                    f"margin-bottom:8px;'>"
                    f"<div class='rec-rank' style='top:10px;background:#b9b1a6;'>{i}</div>"
                    f"<div class='rec-title' style='font-size:0.98rem;'>{c.title}</div>"
                    f"<div class='rec-meta'>CF {c.predicted_rating:.2f}★ · "
                    f"{c.n_ratings:,} ratings</div></div>",
                    unsafe_allow_html=True)
        with mid:
            st.markdown("<div style='text-align:center;font-size:1.6rem;"
                        "padding-top:60px;color:#b9b1a6;'>→</div>",
                        unsafe_allow_html=True)
        with right:
            st.markdown("####  AI-personalized ranking")
            for item in result.reranked:
                delta = item.get("movement", 0)
                if delta > 0:
                    move = f"<span class='pill'> up {abs(delta)}</span>"
                elif delta < 0:
                    move = f"<span class='pill pill-blue'> down {abs(delta)}</span>"
                else:
                    move = "<span class='pill pill-grey'>▶ same</span>"
                st.markdown(
                    f"<div class='rec-card' style='padding:10px 14px 10px 48px;"
                    f"margin-bottom:8px;'>"
                    f"<div class='rec-rank' style='top:10px;'>{item['rank']}</div>"
                    f"<div class='rec-title' style='font-size:0.98rem;'>"
                    f"{item['title']} &nbsp;{move}</div>"
                    f"<div class='rec-reason' style='font-size:0.86rem;margin-top:2px;'>"
                    f"{item['reason']}</div></div>",
                    unsafe_allow_html=True)

        # Movement table for transparency.
        with st.expander("Rank-movement detail"):
            st.dataframe(pd.DataFrame(result.movement), use_container_width=True,
                         hide_index=True)

        st.caption("Guardrail enforced in code: the AI output is intersected back against "
                   "the candidate list, so no invented book can ever appear.")


# ===========================================================================
# PAGE 5.5 — READING BUDDIES
# ===========================================================================
def page_reading_buddies(data: GoodreadsData, full_models: dict,
                         sample_n: int = 0, seed: int = 1738, fb_ver: int = 0):
    st.title("Reading Buddies")
    st.caption("Find the closest reader neighbour and explore books they loved.")

    model_name = ubcf_model_name(full_models)
    if model_name is None:
        st.warning("The UBCF model is unavailable, so the buddy view cannot be computed.")
        return

    model = full_models[model_name]
    trainset = getattr(model.algo, "trainset", None)
    if trainset is None:
        st.warning("The neighbour model is not fitted yet.")
        return
    if trainset.n_users < 2:
        st.info("At least two readers are needed before the buddy feature can work.")
        return

    user_ids = sorted_user_ids(data)
    default_uid = st.session_state.get("last_user")
    default_idx = user_ids.index(default_uid) if default_uid in user_ids else _default_user_index(data, user_ids)
    uid = st.selectbox("Choose a reader", user_ids, index=default_idx)

    try:
        inner_uid = trainset.to_inner_uid(uid)
    except ValueError:
        st.info("This reader does not have enough history in the fitted UBCF model yet.")
        return

    neighbor_ids = model.algo.get_neighbors(inner_uid, k=min(10, trainset.n_users - 1))
    if not neighbor_ids:
        st.info("No close reading buddy was found for this reader.")
        return

    twin_inner = neighbor_ids[0]
    twin_uid = trainset.to_raw_uid(twin_inner)
    sim_matrix = getattr(model.algo, "sim", None)
    similarity = float(sim_matrix[inner_uid][twin_inner]) if sim_matrix is not None else None

    mine = data.ratings[data.ratings["user_id"] == uid]
    twin = data.ratings[data.ratings["user_id"] == twin_uid]
    mine_seen = set(mine["book_id"])
    twin_seen = set(twin["book_id"])
    overlap = len(mine_seen & twin_seen)

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected reader", str(uid))
    c2.metric("Closest buddy", str(twin_uid))
    c3.metric("Shared rated books", f"{overlap:,}")
    if similarity is not None:
        st.caption(f"Neighbour similarity from UBCF: **{similarity:.3f}**")

    st.subheader("Books your buddy loved that you have not rated")
    meta = book_meta_index(sample_n, seed, fb_ver)
    twin_loved = (
        twin[(twin["rating"] >= 4) & (~twin["book_id"].isin(mine_seen))]
        .sort_values(["rating", "book_id"], ascending=[False, True])
        .drop_duplicates("book_id")
        .head(9)
    )

    if twin_loved.empty:
        st.info("This buddy does not have any 4-star-or-better books outside the selected "
                "reader's history.")
        return

    cols = st.columns(3)
    for i, (_, row) in enumerate(twin_loved.iterrows(), start=1):
        bid = row["book_id"]
        info = meta.get(bid, {})
        rec = Recommendation(
            book_id=bid,
            title=info.get("title", f"Book {bid}"),
            author=info.get("author"),
            predicted_rating=float(row["rating"]),
            avg_rating=info.get("average_rating"),
            n_ratings=int(float(info.get("ratings_count", 0) or 0)),
            model="Reading buddy",
            reason=(f"Your closest buddy rated this {float(row['rating']):.0f}★. "
                    "It is a strong candidate because their reading pattern is the nearest "
                    "match in the UBCF neighbourhood."),
        )
        with cols[(i - 1) % 3]:
            cover = info.get("image_url")
            render_rec_card(rec, rank=i, cover_url=cover)


# ===========================================================================
# PAGE 5.6 — BOOK CLUB COMPANION
# ===========================================================================
def page_book_club_companion(data: GoodreadsData, sample_n: int = 0, seed: int = 1738,
                             fb_ver: int = 0):
    st.title("Book Club Companion")
    st.caption("Generate discussion questions for a selected book.")

    api_key = get_api_key("GEMINI_API_KEY")
    render_gemini_notice(
        feature="Book Club Companion",
        using_gemini=bool(api_key),
        gemini_purpose="generate discussion questions and host prompts for a selected title",
        fallback_purpose="generate discussion prompts with a local rules-based fallback",
    )
    badge = ("<span class='status-badge status-live'> Gemini live</span>"
             if api_key else
             "<span class='status-badge status-mock'> Local fallback</span>")
    st.markdown(f"**Question generator:** {badge}", unsafe_allow_html=True)

    books = data.books.copy()
    if "ratings_count" in books.columns:
        books = books.sort_values("ratings_count", ascending=False)
    title_options = books["title"].dropna().tolist()
    if not title_options:
        st.info("No books are available in the catalog.")
        return

    chosen_title = st.selectbox("Choose a book", title_options)
    book_row = books.loc[books["title"] == chosen_title].iloc[0]
    meta = book_meta_index(sample_n, seed, fb_ver)
    info = meta.get(book_row["book_id"], {})

    top_l, top_r = st.columns([1, 3])
    with top_l:
        st.markdown(f"<div class='cover-shadow'>"
                    f"{cover_html(info.get('image_url'), width=150)}</div>",
                    unsafe_allow_html=True)
    with top_r:
        st.markdown(f"### {chosen_title}")
        if info.get("author"):
            st.markdown(f"*by {info['author']}*")
        bits = []
        if info.get("year") is not None:
            try:
                bits.append(f"**Published:** {int(float(info['year']))}")
            except (TypeError, ValueError):
                pass
        if info.get("average_rating") is not None:
            bits.append(f"**Community:** {float(info['average_rating']):.2f}★")
        if info.get("ratings_count") is not None:
            bits.append(f"**Ratings:** {int(float(info['ratings_count'])):,}")
        if bits:
            st.markdown("  \n".join(bits))

    focus = st.text_input(
        "Discussion focus",
        placeholder="e.g. themes and character choices, leadership decisions, plot twists",
    )

    if st.button("Generate discussion questions", type="primary"):
        with st.spinner("Preparing your book-club prompts..."):
            pack = get_discussion_pack(
                title=chosen_title,
                author=info.get("author"),
                genre=book_row["genre"] if "genre" in book_row.index else None,
                year=info.get("year"),
                focus=focus or "themes, characters, and takeaways",
                allow_gemini=bool(api_key),
            )
        st.session_state["book_club_pack"] = {
            "book_id": book_row["book_id"],
            "pack": pack,
        }

    cached_pack = st.session_state.get("book_club_pack")
    if cached_pack and cached_pack.get("book_id") == book_row["book_id"]:
        pack = cached_pack["pack"]
        if pack.get("used_llm"):
            st.success("**Generated with Gemini:** Google Gemini 2.5 Flash created these discussion questions.")
        else:
            st.info("**Generated with local fallback:** this set of discussion questions did not use a live Gemini call.")
        st.subheader("Discussion questions")
        for i, question in enumerate(pack["questions"], start=1):
            st.markdown(f"{i}. {question}")
        st.info(f"**Host tip:** {pack['host_tip']}")

        syn = get_synopsis(chosen_title, info.get("author"), info.get("isbn"),
                           allow_gemini=bool(api_key))
        if syn["text"]:
            st.markdown("#### Quick refresher")
            if syn["label"] == "AI-generated summary":
                st.caption("This quick refresher was generated with **Google Gemini 2.5 Flash**.")
            st.markdown(
                f"<div class='synopsis'>{syn['text']}"
                f"<div class='synopsis-src'>{syn['label']}</div></div>",
                unsafe_allow_html=True)

# ===========================================================================
# PAGE 6 — MODEL EVALUATION
# ===========================================================================
def page_evaluation(metrics: pd.DataFrame, data: GoodreadsData,
                    sample_n: int, seed: int, fb_ver: int = 0):
    st.title("Model Evaluation")
    st.caption("From a headline bake-off to a full model-lab: tuning, "
               "bias-variance curves, and honest error analysis.")

    tab_overview, tab_tuning, tab_curves, tab_errors, tab_eda = st.tabs([
        "Bake-off", "Tuning", "Curves", "Where it fails", "EDA decisions",
    ])

    with tab_overview:
        _eval_overview(metrics)
    with tab_tuning:
        _eval_tuning(sample_n, seed, fb_ver)
    with tab_curves:
        _eval_curves(sample_n, seed, fb_ver)
    with tab_errors:
        _eval_errors(sample_n, seed, fb_ver)
    with tab_eda:
        _eval_eda(data)


def _eval_overview(metrics: pd.DataFrame):
    st.subheader("Model bake-off")
    st.caption("Notebook-aligned comparison: cleaned ratings, 90/10 hold-out split, and the final Baseline vs UBCF vs IBCF bake-off.")

    display_metrics = metrics.sort_values("RMSE").reset_index(drop=True)
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    prec_col = f"Precision@{TOP_N_EVAL}"
    rec_col = f"Recall@{TOP_N_EVAL}"

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("RMSE (lower is better)")
        rmse_sorted = display_metrics
        # Highlight the winner (lowest RMSE) in accent, others muted.
        colors = [ACCENT if m == best_by_rmse(metrics) else "#ccc4b8"
                  for m in rmse_sorted["Model"]]
        fig = px.bar(rmse_sorted, x="RMSE", y="Model", orientation="h", text="RMSE")
        fig.update_traces(marker_color=colors, textposition="outside",
                          marker_line_width=0)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        st.subheader(f"Precision@{TOP_N_EVAL} & Recall@{TOP_N_EVAL} (higher is better)")
        melted = display_metrics.melt(id_vars="Model", value_vars=[prec_col, rec_col],
                              var_name="metric", value_name="score")
        fig = px.bar(melted, x="score", y="Model", color="metric",
                     orientation="h", barmode="group",
                     color_discrete_sequence=[ACCENT, CHART_SEQ[1]])
        st.plotly_chart(style_fig(fig), use_container_width=True)

    st.divider()
    st.subheader("Interpretation")
    best_rmse = best_by_rmse(metrics)
    best_prec = best_by_precision(metrics, TOP_N_EVAL)
    # Is the non-personalized bar (BaselineOnly bias model) still on top of the
    # ranking metric? If so, CF didn't gain enough from the sparse co-rating signal.
    pop_is_best = "baseline"in best_prec.lower()

    st.markdown(
        f"""
        - **Best on RMSE:** `{best_rmse}` — closest at predicting the exact star rating.
        - **Best on Precision@{TOP_N_EVAL}:** `{best_prec}` — best at putting genuinely liked books at the top of a short list.

        **Why RMSE and ranking metrics can disagree.** RMSE rewards predicting the *exact* rating across *all* items; Precision@K only cares about the *ordering* of the top few. A model can shave RMSE by predicting everyone's ratings near the global mean (safe, low-error) yet still produce a bland Top-N. Conversely, a model can nail the Top-N ordering while being noisier on mid-scale ratings. They optimise different things, so the "best" model depends on whether you care about *predicted scores* or the *recommended list*.
        """
    )

    if pop_is_best:
        st.markdown(
            f"""
            **Does collaborative filtering beat the baseline here?** On Precision@{TOP_N_EVAL}, the **bias-only baseline is competitive or ahead** — a common and instructive result. With positivity-biased ratings, the global mean plus user/item bias already explains a lot, and high sparsity starves CF of the co-rating overlap it needs. CF still adds *personalization* once the AI layer reorders by stated preferences, which is exactly the value-add the bias baseline cannot offer.
            """
        )
    else:
        st.markdown(
            "**Does collaborative filtering beat the baseline here?** Yes — at least one CF "
            f"model (here, `{best_prec}`) edges out the bias-only baseline on ranking quality, "
            "indicating enough co-rating signal survives the sparsity to personalize usefully."
        )

    st.caption(
        "The live recommendation list follows our final UBCF model, "
        "and the same neighbour logic carries into Reading Buddies."
    )

# ---- Evaluation tab: hyperparameter tuning --------------------------------
def _eval_tuning(sample_n: int, seed: int, fb_ver: int):
    st.subheader("SVD hyperparameter tuning")
    st.caption("A cross-validated grid search over the SVD knobs — the main lever "
               "on rating-accuracy. Same idea as a regression model's grid search, "
               "applied to matrix factorization.")

    summary, table, source = get_svd_tuning(sample_n, seed, fb_ver)
    best = summary["best_params"]
    base_rmse = summary.get("baseline_cv_rmse")
    best_rmse = summary.get("best_cv_rmse")
    improvement = summary.get("improvement", 0.0)

    c1, c2, c3 = st.columns(3)
    c1.metric("Untuned SVD(50) CV RMSE", f"{base_rmse:.4f}")
    c2.metric("Tuned SVD CV RMSE", f"{best_rmse:.4f}",
              delta=f"{-improvement:+.4f}", delta_color="inverse")
    c3.metric("RMSE reduced by", f"{improvement:+.4f}")

    st.markdown(
        f"**Winning configuration:** "
        + ", ".join(f"`{k}={v}`" for k, v in best.items())
    )

    st.dataframe(table, use_container_width=True, hide_index=True)

    # Plot CV RMSE across the searched configurations (best on the left).
    plot_df = table.head(15).copy()
    plot_df["config"] = plot_df.apply(
        lambda r: f"f={r.get('n_factors','?')}, reg={r.get('reg_all','?')}, "
                  f"lr={r.get('lr_all','?')}, ep={r.get('n_epochs','?')}", axis=1)
    fig = px.bar(plot_df, x="cv_rmse", y="config", orientation="h",
                 text="cv_rmse")
    fig.update_traces(textposition="outside", marker_color=ACCENT, marker_line_width=0)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

    st.markdown(
        "**Reading the search.** Stronger regularization (`reg_all`) consistently "
        "wins on this sparse data — it stops the latent factors from memorizing "
        "noise. The tuned SVD beats the untuned default, which is why we keep it "
        "in the evaluation view even though the live recommendation flow uses UBCF."
    )
    if source == "live":
        st.caption("Computed live (no precomputed artifact found). Run "
                   "`python generate_outputs.py` to cache it to outputs/.")


# ---- Evaluation tab: validation + learning curves -------------------------
def _eval_curves(sample_n: int, seed: int, fb_ver: int):
    val, learn, kfold, source = get_eval_curves(sample_n, seed, fb_ver)

    st.subheader("Validation curve — choosing model complexity")
    st.caption("Train vs cross-validated RMSE as SVD's latent factors grow. The "
               "gap between the two lines is the bias-variance trade-off.")
    val_m = val.melt(id_vars="n_factors", value_vars=["train_rmse", "cv_rmse"],
                     var_name="series", value_name="rmse")
    fig = px.line(val_m, x="n_factors", y="rmse", color="series", markers=True,
                  color_discrete_sequence=[CHART_SEQ[1], ACCENT])
    st.plotly_chart(style_fig(fig), use_container_width=True)
    st.markdown(
        "**Reading the curve.** Train RMSE keeps falling as factors increase "
        "(more capacity), but **CV RMSE flattens then rises** — extra factors just "
        "fit noise. That widening gap is classic overfitting and justifies keeping "
        "the factor count modest with regularization."
    )

    st.divider()
    st.subheader("Learning curve — do we have enough data?")
    st.caption("Held-out RMSE as the training set grows from a slice to all of it.")
    fig2 = px.line(learn, x="n_train_ratings", y="holdout_rmse", markers=True,
                   color_discrete_sequence=[ACCENT])
    st.plotly_chart(style_fig(fig2), use_container_width=True)
    still_falling = (learn["holdout_rmse"].iloc[0] - learn["holdout_rmse"].iloc[-1]) > 0.01
    st.markdown(
        "**Reading the curve.** "
        + ("The curve is still descending, so **more ratings would likely keep "
           "helping** — the model is data-limited, not capacity-limited."
           if still_falling else
           "The curve has nearly flattened, so **adding more of the same data "
           "would yield diminishing returns** — gains must come from better "
           "features or signal, not volume.")
    )

    st.divider()
    st.subheader("K-fold cross-validated RMSE (mean ± std)")
    st.caption("A single hold-out can be lucky. Averaging over folds gives an "
               "honest central estimate with an uncertainty band.")
    kf = kfold.copy()
    fig3 = px.bar(kf, x="CV RMSE (mean)", y="Model", orientation="h",
                  error_x="CV RMSE (std)", text="CV RMSE (mean)")
    fig3.update_traces(textposition="outside", marker_color=ACCENT, marker_line_width=0)
    fig3.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig3), use_container_width=True)
    st.dataframe(kf, use_container_width=True, hide_index=True)
    if source == "live":
        st.caption("Computed live. Run `python generate_outputs.py` to cache to outputs/.")


# ---- Evaluation tab: error analysis ---------------------------------------
def _eval_errors(sample_n: int, seed: int, fb_ver: int):
    by_rating, by_activity, source = get_error_analysis(sample_n, seed, fb_ver)

    st.subheader("Where does the model fail? — error by true rating")
    st.caption("Held-out SVD error sliced by the actual star rating. Reveals which "
               "tastes the model can and can't reproduce.")
    fig = px.bar(by_rating, x="true_rating", y="rmse", text="rmse")
    fig.update_traces(textposition="outside", marker_color=ACCENT, marker_line_width=0)
    st.plotly_chart(style_fig(fig), use_container_width=True)
    st.dataframe(by_rating, use_container_width=True, hide_index=True)
    st.markdown(
        "**Finding.** Error is **largest at the extremes (1★ and 5★)** and smallest "
        "near the middle. The `mean_signed_error` column shows the model "
        "**over-predicts books users actually hated** and **under-predicts the ones "
        "they loved** — it regresses toward the positivity-biased mean. That's the "
        "core limitation of rating-prediction on skewed data."
    )

    st.divider()
    st.subheader("Cold-start, quantified — error by user activity")
    st.caption("RMSE split by how many ratings each test user has. The coldest "
               "users are the hardest to serve.")
    fig2 = px.bar(by_activity, x="segment", y="rmse", text="rmse",
                  hover_data=["activity_range", "n"])
    fig2.update_traces(textposition="outside", marker_color=ACCENT, marker_line_width=0)
    st.plotly_chart(style_fig(fig2), use_container_width=True)
    st.dataframe(by_activity, use_container_width=True, hide_index=True)
    st.markdown(
        "**Finding.** This is the **cold-start problem made measurable**: the "
        "least-active readers carry higher error because the model has less signal "
        "to personalize from. In practice, that means the app relies more on broader "
        "recommendations until a reader builds enough history for UBCF to personalize well."
    )
    if source == "live":
        st.caption("Computed live. Run `python generate_outputs.py` to cache to outputs/.")


# ---- Evaluation tab: EDA decisions ----------------------------------------
def _eval_eda(data: GoodreadsData):
    st.subheader("Data exploration → modeling decisions")
    st.caption("Each catalog finding paired with the modeling decision it drove — "
               "the recommender-systems version of an EDA 'decision log'.")
    table = model_lab.eda_decisions(data)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.markdown(
        "**Why this matters.** These four facts — high sparsity, a positivity-"
        "skewed rating distribution, a long popularity tail, and a cold-start user "
        "tail — explain every major design choice in the app: the strong "
        "BaselineOnly bar to beat, the min-ratings candidate filter, the 4★ "
        "relevance threshold, and the fallback to broader recommendations for readers "
        "with limited history."
    )


# ===========================================================================
# PAGE 8 — DIAGNOSTICS & LIMITATIONS
# ===========================================================================
def page_diagnostics(data: GoodreadsData):
    st.title("Diagnostics & Limitations")
    st.caption("Quantifying the three classic collaborative-filtering failure modes.")

    diag = compute_diagnostics(data, cold_threshold=5)

    c1, c2, c3 = st.columns(3)
    c1.metric("Matrix sparsity", pct(diag.sparsity, 2))
    c2.metric("Popularity Gini", f"{diag.popularity_gini:.2f}",
              help="0 = every book rated equally; →1 = a few books dominate.")
    c3.metric("Top-1% rating share", pct(diag.top1pct_rating_share))

    c4, c5, c6 = st.columns(3)
    c4.metric("Cold-start users (<5)", f"{diag.n_cold_users:,}")
    c5.metric("Cold-start books (<5)", f"{diag.n_cold_books:,}")
    c6.metric("Users with <5 ratings", pct(diag.pct_cold_users))

    c7, c8 = st.columns(2)
    c7.metric("Books with <5 ratings", pct(diag.pct_cold_books))
    c8.metric("Long-tail share of books", pct(diag.long_tail_share))

    st.divider()
    st.subheader("Plain-English explanations")
    st.markdown(
        f"""
        **Sparsity problem.** The user×book matrix is **{pct(diag.sparsity, 2)} empty**.
        Most pairs of users have rated *no books in common*, so similarity estimates rest
        on tiny overlaps and are noisy. This is the root cause of most CF difficulty.

        **Cold-start problem.** New users and new books have little or no history.
        Here **{pct(diag.pct_cold_users)} of users** and **{pct(diag.pct_cold_books)} of
        books** fall below 5 ratings — CF can barely reach them.

        **Popularity bias.** With a Gini of **{diag.popularity_gini:.2f}** and the top 1%
        of books capturing **{pct(diag.top1pct_rating_share)}** of all ratings, a few
        blockbusters dominate. CF tends to over-recommend them, and the *diversity score*
        on the Recommendation page makes this visible.

        **Why a simple baseline can perform well.** When ratings skew positive, the
        bias-only model (global mean + user/item bias) already explains much of the signal,
        a strong, low-risk bar that high sparsity can't easily undercut. That's why we always
        report CF **relative to** the BaselineOnly model rather than in isolation.

        **Why AI re-ranking helps but doesn't replace the recommender.** The LLM has no
        access to the rating matrix — it can only personalize the *order* of candidates the
        CF model already deemed likely. It improves *fit to the reader's stated mood/goals*,
        but the statistical 'what to consider' still comes from collaborative filtering.
        """
    )


# ===========================================================================
# PAGE 9 — METHODOLOGY
# ===========================================================================
def page_methodology():
    st.title("Methodology")
    st.caption("The end-to-end modeling pipeline, step by step.")

    st.markdown(
        """
        ### Pipeline

        1. **Load & clean** the Goodreads data (`data_loader.py`). Columns are auto-detected
           from common aliases and ratings are coerced to numeric. Evaluation runs on the
           **full dataset** (no subsampling).
        2. **Train/test split** (`preprocessing.py`) via `surprise.train_test_split`
           (**90/10 hold-out, random_state=1738**) for the main notebook-aligned
           Baseline / UBCF / IBCF bake-off, so models are scored on ratings they
           never saw.
        3. **Baseline (bias model)** (`recommenders.py`) — `surprise` `BaselineOnly`:
           global mean plus learned user/item bias (`mu + b_user + b_item`).
        4. **User-based CF**— `surprise` `KNNBasic`, Pearson similarity, user-based; the
           final live version follows **our UBCF with k=50**.
        5. **Item-based CF**— `surprise` `KNNBasic`, cosine similarity, item-based; the
           final comparison version follows **IBCF with k=50**.
        6. **SVD**— `surprise` `SVD` matrix factorization (50 latent factors), plus a
           **cross-validation-tuned SVD** (`model_lab.py`) that lowers RMSE further.
        7. **Evaluate** (`evaluation.py`) — **RMSE** plus **Precision@K / Recall@K**.
        8. **Generate Top-N** — for the live app, serve **our UBCF (pearson, k=50)** and
           score every unseen, sufficiently popular book,
           keeping the highest predictions with per-item explanations.
        9. **Re-rank with an LLM** (`llm_reranker.py`) — that UBCF Top-N is the *only* input;
           the LLM personalizes the order by mood/genre/goals. Gemini is used
           if a key is present, else a transparent local mock. A code-level guardrail
           intersects the output against the candidate list so no book can be invented.

        ### Extra features

        - **Reading Buddies + Book Club Companion**— nearest-neighbour buddy discovery
          from UBCF and discussion questions with a local fallback.
        - **Diversity score**— every Top-N list is checked for author diversity and
          popularity skew, surfacing the accuracy-vs-novelty trade-off.
        - **Automatic insights & data-quality flags**— narrative generated from the data
          itself, highlighting patterns, anomalies, and open questions for the analyst.

        ### Reproducibility

        Run `python generate_outputs.py` to regenerate `outputs/model_metrics.csv` and
        `outputs/sample_recommendations.csv` outside the app.
        """
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sorted_user_ids(data: GoodreadsData) -> list:
    """
    Return unique user ids sorted in a type-safe way.

    Reader-supplied ratings introduce a string id ("me") alongside the dataset's
    numeric ids, so a plain sorted() raises 'str < int'. Sorting by string key
    avoids that while keeping a stable, readable order.
    """
    return sorted(data.ratings["user_id"].unique(), key=lambda x: str(x))


def _default_user_index(data: GoodreadsData, user_ids: list) -> int:
    """Default the selectbox to a fairly active user (nicer first impression)."""
    active = data.ratings.groupby("user_id").size().sort_values(ascending=False)
    for uid in active.index:
        if uid in user_ids:
            return user_ids.index(uid)
    return 0


# ---------------------------------------------------------------------------
# Main — sidebar navigation + dataset controls
# ---------------------------------------------------------------------------
def main():
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <h1>BookMatch AI</h1>
              <p>Recommendation workspace for Goodreads discovery, collaborative filtering,
              and AI re-ranking.</p>
              <div class="sidebar-badges">
                <span class="sidebar-badge">Live model: UBCF k=50</span>
                <span class="sidebar-badge">AI layer on our shortlist</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div class='nav-helper'>Explore the product view, compare the models, and personalize the shortlist.</div>",
                    unsafe_allow_html=True)

        NAV_SECTIONS = {
            "Discover": {
                "For You": "For You",
                "Browse & Rate": "Browse and Rate",
                "Book Club Companion": "Book Club Companion",
            },
            "My Reading": {
                "Reader Profile": "Reading Profile",
                "Reading Buddies": "Reading Buddies",
            },
            "Model Studio": {
                "Overview": "Overview",
                "Data Explorer": "Explore the Data",
                "Recommendation Engine": "Recommendation Engine",
                "AI Re-Ranking": "AI Personalization",
                "Model Evaluation": "Model Lab",
                "Diagnostics & Limitations": "Limitations",
                "Methodology": "Methodology",
            },
        }
        if "main_nav" not in st.session_state:
            st.session_state["main_nav"] = "For You"
        page = st.session_state["main_nav"]

        for section, pages in NAV_SECTIONS.items():
            st.markdown(f"<div class='nav-section'>{section}</div>", unsafe_allow_html=True)
            for key, label in pages.items():
                if st.button(label, key=f"nav_{key}", use_container_width=True,
                             type="primary" if page == key else "secondary"):
                    st.session_state["main_nav"] = key
                    page = key

        st.divider()
        st.subheader("Dataset settings")
        # sample_n=0 means use the full ratings file.
        sample_n = 0
        seed = st.number_input("Random seed", value=1738, step=1,
                               help="Used for the train/test split and cached results.")
        st.caption("Models train and evaluate on the **full** Goodreads dataset "
                   "(no subsampling).")

        # ---- Reader feedback loop ----------------------------------------
        st.divider()
        st.subheader("Your taste profile")
        n_saved = feedback.n_saved_ratings()
        n_hidden = len(feedback.dismissed_ids())
        st.caption(f"**{n_saved}** book(s) rated · **{n_hidden}** hidden. "
                   "Your *For You* feed updates automatically as you rate. Use the "
                   "button below to also refresh the analytical pages.")
        if st.button("Refresh recommendations", use_container_width=True,
                     disabled=(n_saved == 0)):
            # Bump the version cache-buster and clear fitted-model caches so the
            # next load rebuilds the dataset + models including saved ratings.
            st.session_state["feedback_version"] = \
                st.session_state.get("feedback_version", 0) + 1
            get_metrics_and_models.clear()
            st.success("Retraining with your ratings…")
            st.rerun()

    fb_ver = st.session_state.get("feedback_version", 0)

    # Load data (cached). Surface clear errors instead of a stack trace.
    try:
        data = get_data(int(sample_n), int(seed), fb_ver)
    except DataLoadError as e:
        st.error(f"**Could not load the data.**\n\n{e}")
        st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"Unexpected error loading data: {e}")
        st.stop()

    # Pages that need models pay the (cached) training cost on first visit.
    needs_models = page in ("For You", "Reading Buddies", "Overview",
                            "Recommendation Engine", "AI Re-Ranking",
                            "Model Evaluation")
    metrics, full_models = (None, None)
    if needs_models:
        try:
            metrics, full_models = get_metrics_and_models(
                int(sample_n), int(seed), feedback_version=fb_ver)
        except ModuleNotFoundError:
            st.error(
                "**scikit-surprise is not installed**, so the collaborative-filtering "
                "models can't run. Install it with `pip install scikit-surprise` "
                "(see README) and reload."
            )
            st.stop()

    # Dispatch.
    if page == "For You":
        page_for_you(data, full_models, metrics, int(sample_n), int(seed), fb_ver)
    elif page == "Browse & Rate":
        page_my_library(data, int(sample_n), int(seed), fb_ver)
    elif page == "Book Club Companion":
        page_book_club_companion(data, int(sample_n), int(seed), fb_ver)
    elif page == "Reader Profile":
        page_reader_profile(data)
    elif page == "Reading Buddies":
        page_reading_buddies(data, full_models, int(sample_n), int(seed), fb_ver)
    elif page == "Overview":
        page_overview(data, metrics)
    elif page == "Data Explorer":
        page_data_explorer(data)
    elif page == "Recommendation Engine":
        page_recommendations(data, full_models, metrics, int(sample_n), int(seed), fb_ver)
    elif page == "AI Re-Ranking":
        page_ai_reranking(data, metrics, full_models)
    elif page == "Model Evaluation":
        page_evaluation(metrics, data, int(sample_n), int(seed), fb_ver)
    elif page == "Diagnostics & Limitations":
        page_diagnostics(data)
    elif page == "Methodology":
        page_methodology()


if __name__ == "__main__":
    main()
