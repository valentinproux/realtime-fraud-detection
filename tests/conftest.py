import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import redis

PAYSIM_PARQUET = Path(__file__).resolve().parents[1] / "data/processed/paysim.parquet"


def synthetic_transactions(n: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Small id pools over ~12 days so customers and recipients repeat and every window is hit
    (PaySim itself almost never repeats a customer)."""
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, 300, size=n))
    return pd.DataFrame(
        {
            "tx_id": np.arange(n),
            "step": steps,
            "type": rng.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], size=n),
            "amount": np.round(rng.lognormal(8, 2, size=n), 2),
            "name_orig": [f"C{i}" for i in rng.integers(0, 300, size=n)],
            "name_dest": [f"D{i}" for i in rng.integers(0, 150, size=n)],
        }
    )


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    return synthetic_transactions()


@pytest.fixture
def redis_client():
    """Real Redis (db 15, flushed). Skipped when unreachable, unless REQUIRE_REDIS=1 (CI)."""
    client = redis.Redis(
        host=os.environ.get("REDIS_HOST", "localhost"),
        port=int(os.environ.get("REDIS_PORT", "6379")),
        db=15,
        decode_responses=True,
    )
    try:
        client.ping()
    except redis.ConnectionError:
        if os.environ.get("REQUIRE_REDIS") == "1":
            raise
        pytest.skip("Redis not reachable (run `make up`)")
    client.flushdb()
    yield client
    client.flushdb()
