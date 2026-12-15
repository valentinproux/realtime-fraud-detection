import pytest
from pydantic import ValidationError

from fraud.schemas import Action, Decision, Transaction, TxType


def make_tx(**overrides):
    base = {
        "tx_id": "t1",
        "step": 1,
        "type": "TRANSFER",
        "amount": 181.0,
        "name_orig": "C1",
        "name_dest": "C2",
    }
    return Transaction(**(base | overrides))


def test_transaction_parses_and_roundtrips_json():
    tx = make_tx()
    assert tx.type is TxType.TRANSFER
    assert Transaction.model_validate_json(tx.model_dump_json()) == tx


def test_balances_are_optional():
    assert make_tx().oldbalance_org is None


@pytest.mark.parametrize(
    "bad",
    [{"amount": -1.0}, {"type": "WIRE"}, {"is_fraud": 2}, {"unexpected": 1}],
)
def test_transaction_rejects_invalid_input(bad):
    with pytest.raises(ValidationError):
        make_tx(**bad)


def test_decision_score_must_be_a_probability():
    ok = Decision(tx_id="t1", score=0.9, action=Action.BLOCK, model_version="1", latency_ms=3.2)
    assert ok.action == "block"
    with pytest.raises(ValidationError):
        Decision(tx_id="t1", score=1.5, action="block", model_version="1", latency_ms=1.0)
