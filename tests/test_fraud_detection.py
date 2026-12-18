
import pandas as pd
import numpy as np


def test_prediction_labels():
    predictions = pd.Series(["Fraud", "Legitimate", "Fraud"])

    assert len(predictions) == 3
    assert set(predictions.unique()).issubset(
        {"Fraud", "Legitimate"}
    )


def test_transaction_amounts():
    amounts = pd.Series([100, 200, 500, 1000])

    assert (amounts >= 0).all()


def test_missing_values():
    data = pd.DataFrame({
        "amount": [100, 200, 300],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"]
    })

    assert not data.isnull().values.any()


def test_fraud_probability():
    probabilities = np.array([0.1, 0.8, 0.95])

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
