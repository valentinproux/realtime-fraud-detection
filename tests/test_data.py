import pandas as pd
import pytest

from fraud.data import COLUMNS, tidy
from fraud.schemas import Transaction


def raw_rows(steps):
    return pd.DataFrame(
        {
            "step": steps,
            "type": ["TRANSFER"] * len(steps),
            "amount": [100.0] * len(steps),
            "nameOrig": [f"C{i}" for i in range(len(steps))],
            "oldbalanceOrg": [100.0] * len(steps),
            "newbalanceOrig": [0.0] * len(steps),
            "nameDest": ["C999"] * len(steps),
            "oldbalanceDest": [0.0] * len(steps),
            "newbalanceDest": [0.0] * len(steps),
            "isFraud": [1] * len(steps),
            "isFlaggedFraud": [0] * len(steps),
        }
    )


def test_tidy_renames_and_adds_ordered_ids():
    df = tidy(raw_rows([1, 1, 2]))
    assert list(df.columns) == ["tx_id", *COLUMNS.values()]
    assert df["tx_id"].tolist() == [0, 1, 2]


def test_tidy_rows_validate_against_transaction_schema():
    row = tidy(raw_rows([1])).drop(columns="is_flagged_fraud").iloc[0].to_dict()
    tx = Transaction(**(row | {"tx_id": str(row["tx_id"])}))
    assert tx.is_fraud == 1


def test_tidy_rejects_unsorted_steps():
    with pytest.raises(ValueError, match="sorted"):
        tidy(raw_rows([2, 1]))
