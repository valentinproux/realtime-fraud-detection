"""Replay PaySim into the `transactions` topic, in event order, at a controlled rate.

Warm-up: features look back up to 7 days, so starting the stream cold would make every recipient
look new. By default the generator starts 7 simulated days (168 steps) before the test period and
sends that history as fast as possible, then throttles to `--rate` from `--realtime-step` on.
The stream scored "live" is therefore the test period the model never saw.

Messages are keyed by customer id: Kafka keeps per-key order within a partition.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from fraud.config import TOPIC_TRANSACTIONS, Settings
from fraud.data import PROCESSED_PATH
from fraud.kafka import make_producer
from fraud.schemas import Transaction

log = logging.getLogger("generator")

COLUMNS = ["tx_id", "step", "type", "amount", "name_orig", "name_dest", "is_fraud"]


def iter_transactions(path: Path, start_step: int, limit: int | None):
    df = pd.read_parquet(path, columns=COLUMNS, filters=[("step", ">=", start_step)])
    df = df.sort_values(["step", "tx_id"], kind="stable")
    if limit:
        df = df.head(limit)
    df["type"] = df["type"].astype(str)
    log.info("loaded %d transactions from step %d", len(df), start_step)
    for row in df.itertuples(index=False):
        yield Transaction(
            tx_id=str(row.tx_id),
            step=int(row.step),
            type=row.type,
            amount=float(row.amount),
            name_orig=row.name_orig,
            name_dest=row.name_dest,
            is_fraud=int(row.is_fraud),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--rate", type=float, default=200.0, help="tx/s once real time starts")
    parser.add_argument("--start-step", type=int, default=633 - 168)
    parser.add_argument("--realtime-step", type=int, default=633)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    producer = make_producer(Settings().kafka_bootstrap)  # no batching delay: measured latency
    sent, t_start, realtime_t0, realtime_n = 0, time.monotonic(), None, 0
    for tx in iter_transactions(args.data, args.start_step, args.limit):
        if tx.step >= args.realtime_step:
            if realtime_t0 is None:
                producer.flush()
                log.info(
                    "warm-up done: %d tx in %.0f s; now %.0f tx/s",
                    sent,
                    time.monotonic() - t_start,
                    args.rate,
                )
                realtime_t0 = time.monotonic()
            delay = realtime_t0 + realtime_n / args.rate - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            realtime_n += 1
        while True:
            try:
                producer.produce(
                    TOPIC_TRANSACTIONS,
                    key=tx.name_orig,
                    value=tx.model_dump_json(exclude_none=True),
                )
                break
            except BufferError:  # local queue full during warm-up: let it drain
                producer.poll(0.1)
        producer.poll(0)
        sent += 1
        if sent % 50_000 == 0:
            log.info("sent %d (step %d)", sent, tx.step)
    producer.flush()
    log.info("done: %d transactions sent", sent)


if __name__ == "__main__":
    main()
