from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def department_risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize complaint volume and sentiment risk by department."""
    data = df.copy()
    data["is_negative"] = data["vader_compound"] <= -0.05
    id_col = "Complaint ID" if "Complaint ID" in data.columns else "clean_text"
    return (
        data.groupby("Department")
        .agg(
            complaint_count=(id_col, "count"),
            avg_compound=("vader_compound", "mean"),
            negative_rate=("is_negative", "mean"),
            urgent_count=("triage", lambda s: int((s == "urgent").sum())),
        )
        .reset_index()
        .sort_values(["negative_rate", "complaint_count"], ascending=[False, False])
    )


def top_terms(df: pd.DataFrame, text_col: str = "clean_text", top_n: int = 25) -> pd.DataFrame:
    """Extract top TF-IDF terms/bigrams from a complaint subset."""
    data = df[df[text_col].astype(str).str.strip() != ""].copy()
    if data.empty:
        return pd.DataFrame(columns=["term", "avg_tfidf"])

    min_df = 1 if len(data) < 200 else 5
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_df=0.95)
    matrix = vectorizer.fit_transform(data[text_col])
    terms = np.array(vectorizer.get_feature_names_out())
    weights = np.asarray(matrix.mean(axis=0)).ravel()
    top_idx = weights.argsort()[-top_n:][::-1]
    return pd.DataFrame({"term": terms[top_idx], "avg_tfidf": weights[top_idx]})
