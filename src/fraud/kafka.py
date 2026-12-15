"""Kafka client factories with the settings that matter for latency.

librdkafka defaults favour throughput: a consumer may wait up to 500 ms for a fetch to fill
(`fetch.wait.max.ms`) and a producer batches for 5 ms (`linger.ms`). On a low-volume stream that
waiting dominates end-to-end latency, so the hot path (worker, scoring) disables both; the
generator, which only needs throughput, keeps a small batching delay.

Delivery semantics: offsets are auto-committed after messages are handed to the application, so
a crash can skip or replay a few messages (at-most-once / at-least-once depending on timing). The
feature state update is not idempotent: exactly-once would need Kafka transactions plus storing
offsets next to the state. Documented as a limitation; fine for this demo.
"""

from __future__ import annotations

from confluent_kafka import Consumer, Producer


def make_producer(bootstrap: str, *, low_latency: bool = True) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap,
            "linger.ms": 0 if low_latency else 20,
            "compression.type": "none" if low_latency else "lz4",
        }
    )


def make_consumer(bootstrap: str, group_id: str, topics: list[str]) -> Consumer:
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
            "fetch.wait.max.ms": 5,
            "fetch.min.bytes": 1,
        }
    )
    consumer.subscribe(topics)
    return consumer
