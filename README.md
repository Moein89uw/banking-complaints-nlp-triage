# Banking Complaints NLP Triage

This repository contains an NLP workflow for streamlining the customer grievance process in retail banking. The project uses complaint narratives to support department routing, sentiment analysis, daily triage, and business insight generation.

The default pipeline uses a lightweight, reproducible baseline:

- Text cleaning and normalization
- TF-IDF feature extraction
- Logistic Regression classification for department routing
- VADER sentiment scoring
- Operational triage labels based on sentiment severity
- Department risk summaries and recurring grievance terms
- Generated figures, tables, and a Markdown report

## Project objective

The business problem is that customer complaints are time-consuming to triage manually, and complaint text is underused for improving products and services. This project shows how NLP can help a bank categorize complaints, identify common grievance drivers, and prioritize cases for review.

## Repository structure

```text
banking-complaints-nlp-triage/
  data/
    sample/
      banking_complaints_sample.csv
    raw/
      .gitkeep
  docs/
    archive/
      original_notebook.ipynb
    data_dictionary.csv
    product_department_mapping.csv
    issues_sample.csv
    original_project_brief.docx
    project_brief.md
  notebooks/
    banking_complaints_nlp_triage.ipynb
  outputs/
    data/
    figures/
    models/
    reports/
  scripts/
    run_analysis.py
    run_data_audit.py
    train_transformer_optional.py
  src/
    banking_complaints_nlp/
  tests/
```

## Data handling note

The full workbook is intentionally **not included** in the GitHub-ready repo. It contains customer complaint narratives and location fields, so it is safer to keep the full file local unless you have explicit permission to publish it.

A small synthetic sample is included so the code can run immediately.

To run the project with the full dataset, place the workbook here:

```text
data/raw/banking_complaints_2023.xlsx
```

The expected main Excel sheet is:

```text
complaints_banking_2023
```

The required columns are:

- `Complaint ID`
- `Date Received`
- `Banking Product`
- `Department`
- `Issue ID`
- `Complaint Description`
- `State`
- `ZIP`
- `Bank Response`

## Quick start

Create and activate a virtual environment, then install the requirements:

```bash
pip install -r requirements.txt
pip install -e .
```

Run the default analysis using the included synthetic sample:

```bash
python scripts/run_analysis.py
```

Run the analysis with the full local workbook:

```bash
python scripts/run_analysis.py --input data/raw/banking_complaints_2023.xlsx
```

Run a data audit only:

```bash
python scripts/run_data_audit.py --input data/raw/banking_complaints_2023.xlsx
```

Run tests:

```bash
pytest
```

## Outputs

After running the pipeline, outputs are written to:

```text
outputs/
  data/
    classification_report.csv
    complaints_with_nlp_scores.csv
    confusion_matrix.csv
    dataset_profile.csv
    department_predictions.csv
    department_risk_summary.csv
    model_metrics.csv
    negative_complaint_top_terms.csv
  figures/
    department_complaint_counts.png
    department_negative_sentiment_rate.png
    department_routing_confusion_matrix.png
    sentiment_distribution.png
    triage_distribution.png
  models/
    department_routing_tfidf_logreg.joblib
  reports/
    analysis_report.md
```

## Methodology

### 1. Data preparation

The pipeline loads complaint data from CSV or Excel, normalizes datatypes, parses `Date Received`, preserves ZIP codes as strings, and removes rows missing the complaint text or target department.

### 2. Text preprocessing

The `preprocessing()` function follows the required order:

1. Lowercase text
2. Remove numbers
3. Remove stopwords
4. Remove punctuation
5. Apply lemmatization

Negation words such as `not` and `never` are preserved because they matter in complaint text.

### 3. Department classification

The baseline routing model uses TF-IDF features and Logistic Regression. The target variable is `Department`, allowing the model to route complaints to product teams such as CASA, Credit Cards, Loans, Credit Reports, Mortgage, Remittance, or Others.

### 4. Sentiment and triage

The sentiment module uses VADER's `SentimentIntensityAnalyzer` when available. The compound score is converted into sentiment and triage categories:

| Compound score | Sentiment |
|---:|---|
| <= -0.05 | negative |
| -0.05 to 0.05 | neutral |
| >= 0.05 | positive |

| Compound score | Triage level |
|---:|---|
| <= -0.60 | urgent |
| <= -0.20 | priority |
| > -0.20 | standard |

## Business use

The sentiment score should not be used as a final decision about whether a complaint is valid. It is better used as a triage signal:

- Route strongly negative complaints to urgent queues.
- Identify departments with high negative sentiment rates.
- Track repeated grievance terms by department.
- Support staffing, training, compliance review, and product-service improvements.

## Notes and limitations

- The included sample data is synthetic and is only for demonstration and testing.
- Model performance from the sample data is not a valid estimate of real-world performance.
- The full dataset should be reviewed for privacy, licensing, and redistribution restrictions before being committed to any public repository.
- The transformer script is intentionally left optional because it requires heavier dependencies and longer training time.
