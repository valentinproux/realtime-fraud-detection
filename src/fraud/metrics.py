"""Prometheus metrics shared by the scoring API and the feature worker.

Latency is recorded as histograms, not averages: p99 is computed in Prometheus with
`histogram_quantile` over the buckets, and only histograms can be aggregated across time and
instances correctly. Buckets are dense below 50 ms, the latency budget.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)  # fmt: skip  (the tail shows backlog delays, e.g. while the worker catches up)
# Calibrated probabilities are small (train base rate ~0.2%): resolution where thresholds sit.
SCORE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0)

# --- scoring API ---------------------------------------------------------------------------------
SCORING_LATENCY = Histogram(
    "fraud_scoring_latency_seconds",
    "Time spent inside the scorer for one transaction (features + model + decision).",
    ["path"],  # http | stream
    buckets=LATENCY_BUCKETS,
)
END_TO_END_LATENCY = Histogram(
    "fraud_end_to_end_latency_seconds",
    "Stream only: transaction produced by the generator -> decision produced by the scorer.",
    buckets=LATENCY_BUCKETS,
)
DECISIONS = Counter("fraud_decisions_total", "Decisions taken.", ["path", "action"])
SCORES = Histogram(
    "fraud_score", "Fraud probability of in-scope transactions.", ["path"], buckets=SCORE_BUCKETS
)
MODEL_VERSION = Gauge("fraud_model_version", "Registry version of the model being served.")
SCORING_ERRORS = Counter(
    "fraud_scoring_errors_total", "Messages or requests that failed.", ["path"]
)

# --- feature worker ------------------------------------------------------------------------------
WORKER_PROCESSED = Counter("fraud_worker_processed_total", "Transactions processed by the worker.")
WORKER_LATENCY = Histogram(
    "fraud_worker_process_seconds",
    "Worker time per transaction: Redis read, features, Redis write, produce.",
    buckets=LATENCY_BUCKETS,
)
WORKER_LAG = Gauge(
    "fraud_worker_consumer_lag", "Messages in `transactions` not yet processed by the worker."
)
