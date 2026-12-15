"""Online feature store: the state of `fraud.features`, kept in Redis.

One key per customer (`cust:<name_orig>`) and per recipient (`dest:<name_dest>`), holding the
JSON-encoded event list. A transaction costs one round trip to read both keys and one to write
them back (pipelined).

The TTL is memory hygiene only: windows are enforced by `features.compute` from event timestamps,
so a key that outlives its window does not change any feature. It is set in wall-clock seconds,
slightly longer than the longest window.

Concurrency: the read-modify-write is not atomic across processes. It is correct with a single
writer, which is how the feature worker runs; scaling out would need per-key partitioning on both
customer and recipient, or a Lua script.
"""

from __future__ import annotations

import json

import redis

from fraud.features import DAY, MAX_WINDOW, CustomerState, DestState, TxLike, compute, update_state

CUSTOMER_PREFIX = "cust:"
DEST_PREFIX = "dest:"
DEFAULT_TTL_SECS = MAX_WINDOW + DAY


def _dumps(obj: list) -> str:
    return json.dumps(obj, separators=(",", ":"))


class RedisFeatureStore:
    def __init__(self, client: redis.Redis, ttl_secs: int = DEFAULT_TTL_SECS) -> None:
        self.client = client
        self.ttl_secs = ttl_secs

    def load(self, tx: TxLike) -> tuple[CustomerState | None, DestState | None]:
        raw_c, raw_d = self.client.mget(CUSTOMER_PREFIX + tx.name_orig, DEST_PREFIX + tx.name_dest)
        customer = CustomerState.from_json(json.loads(raw_c)) if raw_c else None
        dest = DestState.from_json(json.loads(raw_d)) if raw_d else None
        return customer, dest

    def save(self, tx: TxLike, customer: CustomerState, dest: DestState) -> None:
        pipe = self.client.pipeline(transaction=False)
        pipe.set(CUSTOMER_PREFIX + tx.name_orig, _dumps(customer.to_json()), ex=self.ttl_secs)
        pipe.set(DEST_PREFIX + tx.name_dest, _dumps(dest.to_json()), ex=self.ttl_secs)
        pipe.execute()

    def features(self, tx: TxLike) -> dict[str, float]:
        """Read-only: features of `tx` from the current state (what the scoring API does)."""
        return compute(*self.load(tx), tx)

    def process(self, tx: TxLike) -> dict[str, float]:
        """Compute the features of `tx`, then fold `tx` into the state (what the worker does)."""
        customer, dest = self.load(tx)
        features = compute(customer, dest, tx)
        self.save(tx, *update_state(customer, dest, tx))
        return features
