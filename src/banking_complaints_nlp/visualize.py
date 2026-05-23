from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def _save_current(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_department_counts(df: pd.DataFrame, output: Path) -> None:
    counts = df["Department"].value_counts().sort_values()
    plt.figure(figsize=(9, 5))
    counts.plot(kind="barh")
    plt.title("Complaint Volume by Department")
    plt.xlabel("Complaints")
    plt.ylabel("Department")
    _save_current(output)


def plot_sentiment_counts(df: pd.DataFrame, output: Path) -> None:
    counts = df["vader_sentiment"].value_counts().reindex(["negative", "neutral", "positive"]).dropna()
    plt.figure(figsize=(7, 4))
    counts.plot(kind="bar")
    plt.title("Complaint Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Complaints")
    _save_current(output)


def plot_triage_counts(df: pd.DataFrame, output: Path) -> None:
    counts = df["triage"].value_counts().reindex(["urgent", "priority", "standard"]).dropna()
    plt.figure(figsize=(7, 4))
    counts.plot(kind="bar")
    plt.title("Operational Triage Distribution")
    plt.xlabel("Triage Level")
    plt.ylabel("Complaints")
    _save_current(output)


def plot_confusion_matrix(cm_df: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_df.values, display_labels=cm_df.index.tolist())
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    plt.title("Department Routing Confusion Matrix")
    _save_current(output)


def plot_department_risk(risk_df: pd.DataFrame, output: Path) -> None:
    data = risk_df.sort_values("negative_rate")
    plt.figure(figsize=(9, 5))
    plt.barh(data["Department"], data["negative_rate"])
    plt.title("Negative Sentiment Rate by Department")
    plt.xlabel("Negative sentiment rate")
    plt.ylabel("Department")
    _save_current(output)
