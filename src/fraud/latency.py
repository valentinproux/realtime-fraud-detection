"""Measure scoring latency, on the running stack (`make up`), and write results/latency.json.

- http: client-side round trip of `POST /score` (sequential, keep-alive), on real test-period
  transactions. Includes HTTP parsing, the Redis read, feature computation and the model.
- stream: end-to-end latency of the live pipeline. For each decision, the Kafka timestamp of the
  decision (set when the scorer produces it) minus the Kafka timestamp of the original
  transaction (set when the generator produces it): generator -> broker -> feature worker
  (Redis read + write) -> broker -> scorer -> decision. All timestamps come from containers on the
  same Docker VM clock.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from confluent_kafka import Consumer, TopicPartition

from fraud.config import TOPIC_DECISIONS, TOPIC_TRANSACTIONS, Settings
from fraud.data import PROCESSED_PATH

RESULTS = Path("results/latency.json")


def summary(values_ms: list[float]) -> dict[str, float]:
    a = np.asarray(values_ms)
    return {
        "n": int(a.size),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def measure_http(url: str, n: int, warmup: int = 100) -> dict:
    cols = ["tx_id", "step", "type", "amount", "name_orig", "name_dest"]
    df = pd.read_parquet(PROCESSED_PATH, columns=cols, filters=[("step", ">=", 633)])
    df = df.sample(n + warmup, random_state=0).astype({"type": str, "tx_id": str})
    payloads = df.to_dict(orient="records")
    client_ms, server_ms = [], []
    with httpx.Client(base_url=url, timeout=5.0) as client:
        for i, p in enumerate(payloads):
            p["tx_id"] = f"probe-{p['tx_id']}"
            t0 = time.perf_counter()
            r = client.post("/score", json=p)
            elapsed = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            if i >= warmup:
                client_ms.append(elapsed)
                server_ms.append(r.json()["latency_ms"])
    return {"client_round_trip": summary(client_ms), "server_internal": summary(server_ms)}


def _timestamps(consumer: Consumer, topic: str, start_ms: int, end_ms: int) -> dict[str, int]:
    """tx_id -> Kafka timestamp for messages of `topic` in [start_ms, end_ms)."""
    meta = consumer.list_topics(topic, timeout=10).topics[topic]
    parts = [TopicPartition(topic, p, start_ms) for p in meta.partitions]
    consumer.assign(consumer.offsets_for_times(parts, timeout=10))
    out, idle = {}, 0
    while idle < 5:
        msg = consumer.poll(1.0)
        if msg is None:
            idle += 1
            continue
        if msg.error():
            continue
        ts = msg.timestamp()[1]
        if ts >= end_ms:
            continue
        tx_id = msg.key().decode() if topic == TOPIC_DECISIONS else json.loads(msg.value())["tx_id"]
        out[tx_id] = ts
    consumer.unassign()
    return out


def measure_stream(bootstrap: str, seconds: float) -> dict:
    start_ms = int(time.time() * 1000)
    time.sleep(seconds)
    end_ms = int(time.time() * 1000)
    time.sleep(2)  # let in-flight decisions land
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": f"latency-{uuid.uuid4()}",
            "enable.auto.commit": False,
        }
    )
    sent = _timestamps(consumer, TOPIC_TRANSACTIONS, start_ms, end_ms)
    decided = _timestamps(consumer, TOPIC_DECISIONS, start_ms, end_ms + 5000)
    consumer.close()
    latencies = [decided[k] - ts for k, ts in sent.items() if k in decided]
    if not latencies:
        raise RuntimeError(
            "no transaction/decision pairs: is the generator in its real-time phase?"
        )
    return {
        "window_s": seconds,
        "transactions": len(sent),
        "decisions_matched": len(latencies),
        "throughput_tx_s": len(sent) / seconds,
        "end_to_end": summary(latencies),
        "note": "Kafka timestamps have 1 ms resolution",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--stream-seconds", type=float, default=60)
    args = parser.parse_args()

    result = {"http": measure_http(args.url, args.n)}
    print(json.dumps(result, indent=2))
    result["stream"] = measure_stream(Settings().kafka_bootstrap, args.stream_seconds)
    print(json.dumps(result["stream"], indent=2))
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
