from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


@dataclass
class ModelResult:
    pipeline: Pipeline
    metrics: dict
    classification_report_df: pd.DataFrame
    confusion_matrix_df: pd.DataFrame
    predictions: pd.DataFrame


def train_department_classifier(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    target_col: str = "Department",
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    """Train a TF-IDF + Logistic Regression routing model."""
    data = df[[text_col, target_col]].dropna().copy()
    data = data[data[text_col].astype(str).str.strip() != ""]

    min_class_count = data[target_col].value_counts().min()
    stratify = data[target_col] if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        data[text_col],
        data[target_col],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    max_df = 0.95 if len(data) < 1000 else 0.90
    min_df = 1 if len(data) < 1000 else 5
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=max_df,
                    max_features=30000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=3000, class_weight="balanced"),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": int(data[target_col].nunique()),
    }

    labels = sorted(data[target_col].unique())
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "label"})
    cm_df = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
    predictions = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})
    return ModelResult(pipeline, metrics, report_df, cm_df, predictions)
