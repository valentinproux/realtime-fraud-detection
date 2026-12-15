"""Feature worker: `transactions` -> Redis state -> `transactions.enriched`.

For each transaction: read the customer and recipient state from Redis, compute the features
(`fraud.features.compute`), write the updated state back, and publish the transaction with its
features. Runs as a single process: the state update is a read-modify-write on two keys
(customer and recipient) that a customer-keyed partitioning alone would not protect.
"""

from __future__ import annotations

import logging
import signal
import time

import redis
from pydantic import ValidationError

from fraud.config import TOPIC_ENRICHED, TOPIC_TRANSACTIONS, Settings
from fraud.kafka import make_consumer, make_producer
from fraud.schemas import EnrichedTransaction, Transaction
from fraud.store import RedisFeatureStore

log = logging.getLogger("feature-worker")


def main() -> None:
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
        enriched = EnrichedTransaction(transaction=tx, features=store.process(tx))
        producer.produce(
            TOPIC_ENRICHED, key=tx.name_orig, value=enriched.model_dump_json(exclude_none=True)
        )
        producer.poll(0)
        processed += 1
        if time.monotonic() - last_log > 10:
            log.info("processed %d (step %d)", processed, tx.step)
            last_log = time.monotonic()

    producer.flush(5)
    consumer.close()
    log.info("stopped after %d transactions", processed)


if __name__ == "__main__":
    main()
