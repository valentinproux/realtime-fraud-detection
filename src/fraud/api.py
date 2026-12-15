"""Scoring API: HTTP for direct requests and tests, plus a Kafka consumer for the stream.

Two entry points, one model and one decision rule:

- `POST /score` takes a raw transaction, reads the customer and recipient state in Redis
  (read-only: the state is updated by the feature worker from the stream), scores and decides.
- Stream: consumes `transactions.enriched` (features already computed by the worker, see
  `EnrichedTransaction` for why they are not re-read from Redis) and scores each message.

Both publish the decision to `decisions`, keyed by `tx_id`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, HTTPException
from prometheus_client import make_asgi_app
from pydantic import ValidationError

from fraud.config import TOPIC_DECISIONS, TOPIC_ENRICHED, TX_TIMESTAMP_HEADER, Settings
from fraud.kafka import make_consumer, make_producer
from fraud.metrics import (
    DECISIONS,
    END_TO_END_LATENCY,
    MODEL_VERSION,
    SCORES,
    SCORING_ERRORS,
    SCORING_LATENCY,
)
from fraud.model import ScoringModel, load_from_registry
from fraud.schemas import Decision, EnrichedTransaction, Transaction
from fraud.store import RedisFeatureStore

log = logging.getLogger("scoring-api")


class Scorer:
    """Holds the model and the I/O clients; shared by the HTTP handlers and the stream thread."""

    def __init__(self, model: ScoringModel, store: RedisFeatureStore, producer=None) -> None:
        self.model = model
        self.store = store
        self.producer = producer
        MODEL_VERSION.set(float(model.version))

    def decide(self, tx: Transaction, features: dict[str, float], t0: float, path: str) -> Decision:
        score = self.model.score(features, tx.type)
        elapsed = time.perf_counter() - t0
        decision = Decision(
            tx_id=tx.tx_id,
            score=score,
            action=self.model.decide(score),
            model_version=self.model.version,
            latency_ms=elapsed * 1000,
        )
        if self.producer is not None:
            self.producer.produce(TOPIC_DECISIONS, key=tx.tx_id, value=decision.model_dump_json())
            self.producer.poll(0)
        SCORING_LATENCY.labels(path).observe(elapsed)
        DECISIONS.labels(path, decision.action.value).inc()
        if str(tx.type) in self.model.scope_types:
            SCORES.labels(path).observe(score)
        return decision

    def score_http(self, tx: Transaction) -> Decision:
        t0 = time.perf_counter()
        return self.decide(tx, self.store.features(tx), t0, "http")

    def score_enriched(self, raw: bytes, produced_at_ms: int | None = None) -> Decision:
        """`produced_at_ms`: Kafka timestamp of the original transaction (worker header)."""
        t0 = time.perf_counter()
        msg = EnrichedTransaction.model_validate_json(raw)
        decision = self.decide(msg.transaction, msg.features, t0, "stream")
        if produced_at_ms is not None:
            END_TO_END_LATENCY.observe(max(time.time() * 1000 - produced_at_ms, 0) / 1000)
        return decision


def produced_at_ms(msg) -> int | None:
    for key, value in msg.headers() or []:
        if key == TX_TIMESTAMP_HEADER:
            return int(value)
    return None


def run_stream(scorer: Scorer, consumer, stop: threading.Event) -> None:
    log.info("stream scoring on %s", TOPIC_ENRICHED)
    while not stop.is_set():
        msg = consumer.poll(0.5)
        if msg is None:
            continue
        if msg.error():
            log.warning("kafka error: %s", msg.error())
            continue
        try:
            scorer.score_enriched(msg.value(), produced_at_ms(msg))
        except (ValidationError, KeyError) as exc:
            SCORING_ERRORS.labels("stream").inc()
            log.error("message at offset %d skipped: %s", msg.offset(), exc)
    consumer.close()


def load_model_with_retry(
    settings: Settings, attempts: int = 60, wait: float = 5.0
) -> ScoringModel:
    """On a fresh machine the API may start before any model is registered (`make train`)."""
    for i in range(attempts):
        try:
            return load_from_registry(
                settings.mlflow_uri, settings.model_name, settings.model_alias
            )
        except Exception as exc:  # registry down, or no champion yet
            log.warning(
                "model not available (%s), retry %d/%d; run `make train`?", exc, i + 1, attempts
            )
            time.sleep(wait)
    raise RuntimeError("no model could be loaded from the registry")


def create_app(
    scorer_factory: Callable[[], Scorer] | None = None, *, stream: bool = True
) -> FastAPI:
    settings = Settings()

    def default_factory() -> Scorer:
        return Scorer(
            model=load_model_with_retry(settings),
            store=RedisFeatureStore(
                redis.Redis.from_url(settings.redis_url, decode_responses=True)
            ),
            producer=make_producer(settings.kafka_bootstrap),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        scorer = (scorer_factory or default_factory)()
        app.state.scorer = scorer
        stop = threading.Event()
        thread = None
        if stream:
            consumer = make_consumer(settings.kafka_bootstrap, "scoring-api", [TOPIC_ENRICHED])
            thread = threading.Thread(target=run_stream, args=(scorer, consumer, stop), daemon=True)
            thread.start()
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=5)
        if scorer.producer is not None:
            scorer.producer.flush(5)

    app = FastAPI(title="Northwind Bank fraud scoring", lifespan=lifespan)
    app.mount("/metrics", make_asgi_app())

    @app.get("/health")
    def health() -> dict:
        model = app.state.scorer.model
        return {"status": "ok", "model_version": model.version}

    @app.get("/model")
    def model_info() -> dict:
        m = app.state.scorer.model
        return {
            "version": m.version,
            "features": list(m.features),
            "scope_types": list(m.scope_types),
            "thresholds": {"review": m.thresholds.review, "block": m.thresholds.block},
        }

    @app.post("/score", response_model=Decision)
    def score(tx: Transaction) -> Decision:
        try:
            return app.state.scorer.score_http(tx)
        except redis.RedisError as exc:
            SCORING_ERRORS.labels("http").inc()
            raise HTTPException(
                status_code=503, detail=f"feature store unavailable: {exc}"
            ) from exc

    return app


app = create_app()
