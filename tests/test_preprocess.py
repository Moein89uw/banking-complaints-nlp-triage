from banking_complaints_nlp.preprocess import preprocessing


def test_preprocessing_removes_numbers_and_punctuation():
    text = "I paid $500.00, but the bank did NOT fix account #123!"
    cleaned = preprocessing(text)
    assert "500" not in cleaned
    assert "123" not in cleaned
    assert "not" in cleaned
    assert "$" not in cleaned
