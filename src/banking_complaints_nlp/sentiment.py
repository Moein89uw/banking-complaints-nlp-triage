from __future__ import annotations

import pandas as pd

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except Exception:  # pragma: no cover - package may not be installed in CI
    SentimentIntensityAnalyzer = None

NEGATIVE_WORDS = {
    "fraud", "wrong", "delay", "delayed", "locked", "denied", "closed", "fee",
    "fees", "late", "stress", "hardship", "unresolved", "incorrect", "problem",
    "dispute", "complaint", "not", "never", "failed", "unable", "hostage",
}
POSITIVE_WORDS = {"resolved", "helpful", "polite", "corrected", "approved", "refund", "relief"}


def _fallback_scores(text: str) -> dict[str, float]:
    words = set(str(text).lower().split())
    neg_hits = len(words & NEGATIVE_WORDS)
    pos_hits = len(words & POSITIVE_WORDS)
    raw = (pos_hits - neg_hits) / max(pos_hits + neg_hits, 1)
    compound = max(min(raw, 1.0), -1.0)
    neg = max(-compound, 0.0)
    pos = max(compound, 0.0)
    neu = max(1.0 - neg - pos, 0.0)
    return {"neg": neg, "neu": neu, "pos": pos, "compound": compound}


def get_sentiment_scores(texts) -> pd.DataFrame:
    """Return VADER sentiment scores, with a small fallback for lightweight tests."""
    analyzer = SentimentIntensityAnalyzer() if SentimentIntensityAnalyzer is not None else None
    rows = []
    for text in texts:
        scores = analyzer.polarity_scores(str(text)) if analyzer is not None else _fallback_scores(text)
        rows.append(
            {
                "vader_neg": scores["neg"],
                "vader_neu": scores["neu"],
                "vader_pos": scores["pos"],
                "vader_compound": scores["compound"],
            }
        )
    return pd.DataFrame(rows)


def sentiment_bucket(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def triage_level(compound: float) -> str:
    if compound <= -0.60:
        return "urgent"
    if compound <= -0.20:
        return "priority"
    return "standard"
