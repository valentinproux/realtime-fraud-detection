import math
from types import SimpleNamespace

import pytest

from fraud.features import (
    FEATURE_NAMES,
    NO_HISTORY_SECS,
    CustomerState,
    DestState,
    compute,
    replay,
    update_state,
)


def tx(step, amount=100.0, orig="C1", dest="D1", type="TRANSFER"):
    return SimpleNamespace(step=step, type=type, amount=amount, name_orig=orig, name_dest=dest)


def run(txs):
    return list(replay(txs))


def test_first_transaction_has_no_history():
    f = compute(None, None, tx(5, amount=99.0))
    assert list(f) == list(FEATURE_NAMES)
    assert f["amount_log"] == pytest.approx(math.log(100.0))
    assert f["tx_count_1h"] == f["tx_count_24h"] == f["amount_sum_24h"] == 0
    assert f["amount_ratio_7d"] == 1.0
    assert f["secs_since_last_tx"] == f["dest_secs_since_last_tx"] == NO_HISTORY_SECS
    assert f["new_dest"] == 1.0
    assert f["type_TRANSFER"] == 1.0 and f["type_CASH_OUT"] == 0.0


def test_customer_windows():
    # steps are hours: events at t-0h (same step, earlier), t-5h, t-30h, t-200h (> 7 days)
    feats = run(
        [
            tx(0, 50.0, dest="A"),
            tx(170, 10.0, dest="B"),
            tx(195, 20.0, dest="C"),
            tx(200, 30.0, dest="D"),
            tx(200, 60.0, dest="B"),
        ]
    )[-1]
    assert feats["tx_count_1h"] == 1  # the earlier transaction in the same step
    assert feats["tx_count_24h"] == 2  # t-0h and t-5h; t-30h is outside 24 h
    assert feats["amount_sum_24h"] == 50.0
    assert feats["amount_ratio_7d"] == pytest.approx(60.0 / 20.0)  # mean of 10, 20, 30
    assert feats["secs_since_last_tx"] == 0.0
    assert feats["new_dest"] == 0.0  # paid B 30 h earlier


def test_destination_features_count_distinct_senders():
    feats = run(
        [
            tx(1, orig="C1", dest="M"),
            tx(10, orig="C2", dest="M"),
            tx(11, orig="C2", dest="M"),
            tx(30, orig="C3", dest="M"),
        ]
    )[-1]
    assert feats["dest_fan_in_24h"] == 1  # only C2 (steps 10, 11) is within 24 h of step 30
    assert feats["dest_tx_count_7d"] == 3
    assert feats["dest_secs_since_last_tx"] == 19 * 3600


def test_update_state_does_not_mutate_inputs():
    c, d = CustomerState([(0, 1.0, "D1")]), DestState([(0, "C1")])
    update_state(c, d, tx(1))
    assert c.events == [(0, 1.0, "D1")] and d.events == [(0, "C1")]


def test_no_leakage_from_future_transactions(synthetic_df):
    """Changing every transaction after position k must not change any feature up to k."""
    k = 5_000
    before = run(synthetic_df.itertuples(index=False))
    tampered = synthetic_df.copy()
    tampered.loc[k + 1 :, "amount"] *= 1000
    tampered.loc[k + 1 :, "name_dest"] = tampered.loc[k + 1 :, "name_orig"]
    after = run(tampered.itertuples(index=False))
    assert before[: k + 1] == after[: k + 1]


def test_eviction_is_invisible(synthetic_df):
    """Replay with eviction == naive loop that keeps every state forever."""
    customers, dests, naive = {}, {}, []
    for t in synthetic_df.itertuples(index=False):
        c, d = customers.get(t.name_orig), dests.get(t.name_dest)
        naive.append(compute(c, d, t))
        customers[t.name_orig], dests[t.name_dest] = update_state(c, d, t)
    assert run(synthetic_df.itertuples(index=False)) == naive


def test_state_json_roundtrip():
    c = CustomerState([(3600, 12.5, "D1")])
    d = DestState([(3600, "C1")])
    assert CustomerState.from_json(c.to_json()) == c
    assert DestState.from_json(d.to_json()) == d


def test_replay_rejects_out_of_order_stream():
    with pytest.raises(ValueError, match="out of order"):
        run([tx(5), tx(4)])


def test_events_later_than_the_transaction_are_ignored():
    """Guard against an out-of-order stream: state holding a future event must not leak it."""
    future = CustomerState([(10 * 3600, 500.0, "D1")])
    future_dest = DestState([(10 * 3600, "C9")])
    f = compute(future, future_dest, tx(5))
    assert f == compute(None, None, tx(5))
