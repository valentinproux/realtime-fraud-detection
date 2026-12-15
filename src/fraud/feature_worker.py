"""Feature worker: `transactions` -> Redis state -> `transactions.enriched`.

For each transaction: read the customer and recipient state from Redis, compute the features
(`fraud.features.compute`), write the updated state back, and publish the transaction with its
features. Runs as a single process: the state update is a read-modify-write on two keys
(customer and recipient) that a customer-keyed partitioning alone would not protect.
"""

from __future__ import annotations

import logging
import os
import signal
import time

import redis
from confluent_kafka import TopicPartition
from prometheus_client import start_http_server
from pydantic import ValidationError

from fraud.config import TOPIC_ENRICHED, TOPIC_TRANSACTIONS, TX_TIMESTAMP_HEADER, Settings
from fraud.kafka import make_consumer, make_producer
from fraud.metrics import WORKER_LAG, WORKER_LATENCY, WORKER_PROCESSED
from fraud.schemas import EnrichedTransaction, Transaction
from fraud.store import RedisFeatureStore

log = logging.getLogger("feature-worker")


def consumer_lag(consumer, partition: int, offset: int) -> int:
    """Messages behind the end of the log, from the broker's high watermark."""
    _, high = consumer.get_watermark_offsets(
        TopicPartition(TOPIC_TRANSACTIONS, partition), cached=True
    )
    return max(high - offset - 1, 0)


def main() -> None:
    start_http_server(int(os.environ.get("METRICS_PORT", "8001")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    store = RedisFeatureStore(redis.Redis.from_url(settings.redis_url, decode_responses=True))
    consumer = make_consumer(settings.kafka_bootstrap, "feature-worker", [TOPIC_TRANSACTIONS])
    producer = make_producer(settings.kafka_bootstrap)

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    processed, last_log = 0, time.monotonic()
    log.info("consuming %s", TOPIC_TRANSACTIONS)
    while running:
        msg = consumer.poll(0.5)
        if msg is None:
            continue
        if msg.error():
            log.warning("kafka error: %s", msg.error())
            continue
        try:
            tx = Transaction.model_validate_json(msg.value())
        except ValidationError as exc:  # a dead-letter topic would be the production answer
            log.error("invalid message at offset %d skipped: %s", msg.offset(), exc)
            continue
        with WORKER_LATENCY.time():
            enriched = EnrichedTransaction(transaction=tx, features=store.process(tx))
            producer.produce(
                TOPIC_ENRICHED,
                key=tx.name_orig,
                value=enriched.model_dump_json(exclude_none=True),
                headers={TX_TIMESTAMP_HEADER: str(msg.timestamp()[1])},
            )
            producer.poll(0)
        WORKER_PROCESSED.inc()
        processed += 1
        if time.monotonic() - last_log > 5:
            WORKER_LAG.set(consumer_lag(consumer, msg.partition(), msg.offset()))
            log.info("processed %d (step %d)", processed, tx.step)
            last_log = time.monotonic()

    producer.flush(5)
    consumer.close()
    log.info("stopped after %d transactions", processed)


if __name__ == "__main__":
    main()
