"""Runtime settings, read from the environment (12-factor style).

Defaults target a process running on the host against `make up`; docker-compose.yml overrides
them with in-network addresses (redpanda:9092, redis, mlflow:5000).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    kafka_bootstrap: str = field(default_factory=lambda: _env("KAFKA_BOOTSTRAP", "localhost:19092"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    mlflow_uri: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://localhost:5050")
    )
    model_name: str = field(default_factory=lambda: _env("MODEL_NAME", "fraud-detector"))
    model_alias: str = field(default_factory=lambda: _env("MODEL_ALIAS", "champion"))


TOPIC_TRANSACTIONS = "transactions"
TOPIC_ENRICHED = "transactions.enriched"
TOPIC_DECISIONS = "decisions"
# Header carrying the Kafka timestamp of the original transaction, for end-to-end latency.
TX_TIMESTAMP_HEADER = "tx_produced_at_ms"
