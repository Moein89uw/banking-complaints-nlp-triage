# Project Brief: Streamlining the Customer Grievance Process

This project applies Natural Language Processing (NLP) to banking complaint data to improve daily complaint triage, department routing, and grievance insights.

## Objective

Use text preprocessing, TF-IDF features, complaint classification, and VADER sentiment analysis to support the customer grievance process in retail banking.

## Required Tasks

1. Read and inspect the complaint dataset.
2. Correct datatypes and report the complaint date range.
3. Define a `preprocessing()` function that lowercases text, removes numbers, removes stopwords, removes punctuation, and applies lemmatization.
4. Clean the `Complaint Description` field.
5. Convert cleaned complaint text into TF-IDF features.
6. Treat `Department` as the target variable and build a classification model for complaint routing.
7. Use `SentimentIntensityAnalyzer` to score complaint sentiment.
8. Translate sentiment scores into operational and business insights for the bank.
