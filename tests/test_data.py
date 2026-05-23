from pathlib import Path

from banking_complaints_nlp.data import clean_schema, load_complaints


def test_load_sample_data():
    path = Path("data/sample/banking_complaints_sample.csv")
    df = clean_schema(load_complaints(path))
    assert not df.empty
    assert "Complaint Description" in df.columns
    assert "Department" in df.columns
    assert df["Department"].nunique() >= 2
