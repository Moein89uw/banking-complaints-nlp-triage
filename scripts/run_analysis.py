from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from banking_complaints_nlp.data import clean_schema, dataset_profile, load_complaints
from banking_complaints_nlp.insights import department_risk_summary, top_terms
from banking_complaints_nlp.modeling import train_department_classifier
from banking_complaints_nlp.preprocess import preprocessing
from banking_complaints_nlp.reporting import write_markdown_report
from banking_complaints_nlp.sentiment import get_sentiment_scores, sentiment_bucket, triage_level
from banking_complaints_nlp.visualize import (
    plot_confusion_matrix,
    plot_department_counts,
    plot_department_risk,
    plot_sentiment_counts,
    plot_triage_counts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the banking complaints NLP analysis pipeline.")
    parser.add_argument(
        "--input",
        default="data/sample/banking_complaints_sample.csv",
        help="Path to CSV or Excel complaint dataset.",
    )
    parser.add_argument(
        "--sheet-name",
        default="complaints_banking_2023",
        help="Excel sheet name for the full workbook.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    figures_dir = output_dir / "figures"
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    for folder in [data_dir, figures_dir, models_dir, reports_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    df = clean_schema(load_complaints(args.input, sheet_name=args.sheet_name))
    profile = dataset_profile(df)

    df["clean_text"] = df["Complaint Description"].apply(preprocessing)

    sentiment_scores = get_sentiment_scores(df["Complaint Description"])
    df = pd.concat([df.reset_index(drop=True), sentiment_scores], axis=1)
    df["vader_sentiment"] = df["vader_compound"].apply(sentiment_bucket)
    df["triage"] = df["vader_compound"].apply(triage_level)

    result = train_department_classifier(df)
    risk_df = department_risk_summary(df)
    negative_df = df[df["vader_sentiment"] == "negative"].copy()
    terms_df = top_terms(negative_df if not negative_df.empty else df)

    df.to_csv(data_dir / "complaints_with_nlp_scores.csv", index=False)
    pd.DataFrame([profile]).to_csv(data_dir / "dataset_profile.csv", index=False)
    pd.DataFrame([result.metrics]).to_csv(data_dir / "model_metrics.csv", index=False)
    result.classification_report_df.to_csv(data_dir / "classification_report.csv", index=False)
    result.confusion_matrix_df.to_csv(data_dir / "confusion_matrix.csv")
    result.predictions.to_csv(data_dir / "department_predictions.csv", index=False)
    risk_df.to_csv(data_dir / "department_risk_summary.csv", index=False)
    terms_df.to_csv(data_dir / "negative_complaint_top_terms.csv", index=False)

    with open(data_dir / "dataset_profile.json", "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    joblib.dump(result.pipeline, models_dir / "department_routing_tfidf_logreg.joblib")

    plot_department_counts(df, figures_dir / "department_complaint_counts.png")
    plot_sentiment_counts(df, figures_dir / "sentiment_distribution.png")
    plot_triage_counts(df, figures_dir / "triage_distribution.png")
    plot_confusion_matrix(result.confusion_matrix_df, figures_dir / "department_routing_confusion_matrix.png")
    plot_department_risk(risk_df, figures_dir / "department_negative_sentiment_rate.png")

    write_markdown_report(
        reports_dir / "analysis_report.md",
        profile=profile,
        metrics=result.metrics,
        risk_df=risk_df,
        sentiment_counts=df["vader_sentiment"].value_counts(),
        triage_counts=df["triage"].value_counts(),
        top_terms_df=terms_df,
    )

    print("Pipeline complete.")
    print(f"Rows analyzed: {profile['rows']}")
    print(f"Accuracy: {result.metrics['accuracy']:.3f}")
    print(f"Macro F1: {result.metrics['macro_f1']:.3f}")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
