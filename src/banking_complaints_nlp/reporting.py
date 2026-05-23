from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_markdown_report(
    path: Path,
    profile: dict,
    metrics: dict,
    risk_df: pd.DataFrame,
    sentiment_counts: pd.Series,
    triage_counts: pd.Series,
    top_terms_df: pd.DataFrame,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    risk_table = risk_df.head(10).to_markdown(index=False)
    terms_table = top_terms_df.head(15).to_markdown(index=False)
    sentiment_table = sentiment_counts.rename_axis("sentiment").reset_index(name="complaints").to_markdown(index=False)
    triage_table = triage_counts.rename_axis("triage").reset_index(name="complaints").to_markdown(index=False)

    text = f"""# Banking Complaints NLP Analysis Report

## Dataset profile

- Rows analyzed: {profile.get('rows')}
- Columns: {profile.get('columns')}
- Date range: {profile.get('date_min')} to {profile.get('date_max')}
- Departments: {profile.get('departments')}
- Total missing values after schema cleaning: {profile.get('missing_values_total')}

## Department routing model

The routing model uses TF-IDF features from cleaned complaint descriptions and a Logistic Regression classifier with balanced class weights.

- Accuracy: {metrics.get('accuracy', 0):.3f}
- Macro F1: {metrics.get('macro_f1', 0):.3f}
- Weighted F1: {metrics.get('weighted_f1', 0):.3f}
- Training rows: {metrics.get('train_rows')}
- Test rows: {metrics.get('test_rows')}

## Sentiment distribution

{sentiment_table}

## Operational triage distribution

{triage_table}

## Department risk summary

{risk_table}

## Common grievance terms in negative complaints

{terms_table}

## Business interpretation

Sentiment scores can be used as an operational triage signal, not as a final judgment about complaint validity. Complaints with strongly negative compound scores can be routed to urgent review queues, departments with high negative rates can be flagged for root-cause review, and recurring terms in negative complaints can guide training, policy review, and product-service improvements.

The department classifier can support initial routing to product teams. It should be deployed as a decision-support tool with human review for high-risk cases, regulatory complaints, and low-confidence predictions.
"""
    path.write_text(text, encoding="utf-8")
