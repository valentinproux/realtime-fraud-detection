"""Training/serving parity: offline replay and the online Redis path give identical features.

The online side goes through the real serving path: each row is serialised to JSON, parsed back
as a `Transaction` (as the worker does with a Kafka message), and processed against Redis.
Equality is exact, not approximate: both sides run the same code on the same floats.
"""

import pandas as pd
import pytest

from fraud.features import replay
from fraud.schemas import Transaction
from fraud.store import RedisFeatureStore
from tests.conftest import PAYSIM_PARQUET

N = 10_000


def online_features(df: pd.DataFrame, client) -> list[dict[str, float]]:
    store = RedisFeatureStore(client)
    out = []
    for row in df.to_dict(orient="records"):
        message = Transaction(
            tx_id=str(row["tx_id"]),
            step=row["step"],
            type=row["type"],
            amount=row["amount"],
            name_orig=row["name_orig"],
            name_dest=row["name_dest"],
        ).model_dump_json()
        out.append(store.process(Transaction.model_validate_json(message)))
    return out


def assert_parity(df: pd.DataFrame, client) -> None:
    offline = list(replay(df.itertuples(index=False)))
    online = online_features(df, client)
    assert len(offline) == len(online) == len(df)
    mismatches = [i for i, (a, b) in enumerate(zip(offline, online, strict=True)) if a != b]
    assert not mismatches, f"{len(mismatches)} rows differ, first: {mismatches[0]}"


def test_parity_synthetic(synthetic_df, redis_client):
    """Always runs (CI included): repeated ids exercise every window and the dest history."""
    assert_parity(synthetic_df, redis_client)


@pytest.mark.skipif(not PAYSIM_PARQUET.exists(), reason="PaySim not downloaded (make data)")
def test_parity_paysim(redis_client):
    """First 10,000 PaySim transactions, in stream order."""
    cols = ["tx_id", "step", "type", "amount", "name_orig", "name_dest"]
    df = pd.read_parquet(PAYSIM_PARQUET, columns=cols).head(N)
    df["type"] = df["type"].astype(str)
    assert_parity(df, redis_client)
