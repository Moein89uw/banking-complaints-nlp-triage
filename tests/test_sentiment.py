from banking_complaints_nlp.sentiment import sentiment_bucket, triage_level


def test_sentiment_bucket_thresholds():
    assert sentiment_bucket(-0.6) == "negative"
    assert sentiment_bucket(0.0) == "neutral"
    assert sentiment_bucket(0.5) == "positive"


def test_triage_thresholds():
    assert triage_level(-0.8) == "urgent"
    assert triage_level(-0.3) == "priority"
    assert triage_level(0.1) == "standard"
