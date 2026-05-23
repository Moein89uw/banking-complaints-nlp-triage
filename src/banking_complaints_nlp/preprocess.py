from __future__ import annotations

import re
import string

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATION_WORDS = {"no", "not", "nor", "never", "none", "nothing", "nowhere"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

try:
    from nltk.stem import WordNetLemmatizer

    _lemmatizer = WordNetLemmatizer()
except Exception:  # pragma: no cover - fallback for minimal environments
    _lemmatizer = None


def _fallback_lemma(token: str) -> str:
    """A conservative fallback when NLTK WordNet resources are unavailable."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def lemmatize_token(token: str) -> str:
    if _lemmatizer is None:
        return _fallback_lemma(token)
    try:
        return _lemmatizer.lemmatize(token)
    except LookupError:
        return _fallback_lemma(token)


def preprocessing(text: str) -> str:
    """Clean complaint text in the required project order.

    Order:
    1. lowercase
    2. remove numbers
    3. remove stopwords
    4. remove punctuation
    5. lemmatization
    """
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)
    tokens = [token for token in text.split() if token not in STOP_WORDS]
    text = " ".join(tokens)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatize_token(token) for token in text.split() if token]
    return " ".join(tokens)
