"""Locust scenario: POST /score with real transactions from the PaySim test period.

Each simulated user waits an exponentially distributed time between requests (mean
1 / LOAD_RATE_PER_USER s), so the offered load is a Poisson process of rate users x rate: a target
rate, not "as fast as possible", which is what makes "maximum sustained throughput at p99 < 50 ms"
measurable.

Why not `constant_throughput`: all users start together and keep the same phase, so the server
receives synchronised bursts (25 requests at once every 100 ms at 250 req/s). Measured: client p99
64 ms with bursts vs ~6 ms with spread arrivals at the same mean rate. Independent random arrivals
are the standard model of many unrelated customers paying.
"""

import itertools
import os
import random

import pandas as pd
from locust import task
from locust.contrib.fasthttp import FastHttpUser

RATE_PER_USER = float(os.environ.get("LOAD_RATE_PER_USER", "10"))
DATA = os.environ.get("LOAD_DATA", "data/processed/paysim.parquet")

_cols = ["tx_id", "step", "type", "amount", "name_orig", "name_dest"]
_df = pd.read_parquet(DATA, columns=_cols, filters=[("step", ">=", 633)])
_PAYLOADS = _df.astype({"type": str, "tx_id": str}).to_dict(orient="records")
random.Random(0).shuffle(_PAYLOADS)
_counter = itertools.count()


class ScoringUser(FastHttpUser):
    def wait_time(self):
        return random.expovariate(RATE_PER_USER)

    @task
    def score(self):
        i = next(_counter)
        payload = dict(_PAYLOADS[i % len(_PAYLOADS)])
        payload["tx_id"] = f"load-{i}"
        with self.client.post("/score", json=payload, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
