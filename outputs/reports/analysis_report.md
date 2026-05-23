# Banking Complaints NLP Analysis Report

## Dataset profile

- Rows analyzed: 168
- Columns: 9
- Date range: 2023-01-07 to 2023-10-19
- Departments: 7
- Total missing values after schema cleaning: 0

## Department routing model

The routing model uses TF-IDF features from cleaned complaint descriptions and a Logistic Regression classifier with balanced class weights.

- Accuracy: 1.000
- Macro F1: 1.000
- Weighted F1: 1.000
- Training rows: 134
- Test rows: 34

## Sentiment distribution

| sentiment   |   complaints |
|:------------|-------------:|
| negative    |          133 |
| neutral     |           35 |

## Operational triage distribution

| triage   |   complaints |
|:---------|-------------:|
| urgent   |          131 |
| standard |           35 |
| priority |            2 |

## Department risk summary

| Department     |   complaint_count |   avg_compound |   negative_rate |   urgent_count |
|:---------------|------------------:|---------------:|----------------:|---------------:|
| Remittance     |                24 |      -1        |        1        |             24 |
| CASA           |                24 |      -0.916667 |        0.916667 |             22 |
| Credit Reports |                24 |      -0.791667 |        0.791667 |             19 |
| Loans          |                24 |      -0.791667 |        0.791667 |             19 |
| Credit Cards   |                24 |      -0.694444 |        0.75     |             16 |
| Mortgage       |                24 |      -0.75     |        0.75     |             18 |
| Others         |                24 |      -0.541667 |        0.541667 |             13 |

## Common grievance terms in negative complaints

| term             |   avg_tfidf |
|:-----------------|------------:|
| bank             |   0.0745315 |
| review           |   0.0601839 |
| issue            |   0.0511167 |
| service          |   0.050303  |
| bank review      |   0.0486476 |
| correct          |   0.0486476 |
| record correct   |   0.0486476 |
| want             |   0.0486476 |
| review record    |   0.0486476 |
| correct issue    |   0.0486476 |
| record           |   0.0486476 |
| want bank        |   0.0486476 |
| customer         |   0.0477908 |
| customer service |   0.0477908 |
| not              |   0.0471758 |

## Business interpretation

Sentiment scores can be used as an operational triage signal, not as a final judgment about complaint validity. Complaints with strongly negative compound scores can be routed to urgent review queues, departments with high negative rates can be flagged for root-cause review, and recurring terms in negative complaints can guide training, policy review, and product-service improvements.

The department classifier can support initial routing to product teams. It should be deployed as a decision-support tool with human review for high-risk cases, regulatory complaints, and low-confidence predictions.
