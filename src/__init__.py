"""Goodreads AI Recommendation Lab - source package.

Modules:
    utils         - shared helpers (column detection, sparsity, API keys)
    data_loader   - load & normalize the Goodreads CSVs into a tidy schema
    eda           - exploratory analysis + automatic written insights
    preprocessing - surprise train/test split + cold-start diagnostics
    recommenders  - popularity baseline, UBCF, IBCF, SVD models
    evaluation    - RMSE, Precision@K, Recall@K, model bake-off
    llm_reranker  - Gemini-powered (with local fallback) candidate re-ranking
"""
