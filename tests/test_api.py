import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud.api import Scorer, create_app
from fraud.evaluation import Thresholds
from fraud.features import FEATURE_NAMES, replay
from fraud.model import ScoringModel
from fraud.schemas import Decision, EnrichedTransaction, Transaction
from fraud.store import RedisFeatureStore
from tests.conftest import synthetic_transactions

FEATURES = tuple(f for f in FEATURE_NAMES if not f.startswith("type_")) + ("type_TRANSFER",)


class FakeProducer:
    def __init__(self):
        self.messages = []

    def produce(self, topic, key, value):
        self.messages.append((topic, key, json.loads(value)))

    def poll(self, timeout):
        return 0

    def flush(self, timeout=None):
        return 0


@pytest.fixture(scope="module")
def sk_model():
    """A small LightGBM fitted on synthetic features with an artificial label."""
    df = synthetic_transactions(5_000)
    x = pd.DataFrame(list(replay(df.itertuples(index=False))))[list(FEATURES)]
    y = ((x["amount_log"] > 10) & (x["dest_tx_count_7d"] < 20)).astype(int)
    return lgb.LGBMClassifier(n_estimators=20, random_state=0, verbose=-1).fit(x, y), x


@pytest.fixture
def scoring_model(sk_model):
    model, _ = sk_model
    return ScoringModel(
        version="7",
        features=FEATURES,
        scope_types=("TRANSFER", "CASH_OUT"),
        thresholds=Thresholds(review=0.3, block=0.8),
        booster=model.booster_,
    )


@pytest.fixture
def client(scoring_model, redis_client):
    producer = FakeProducer()
    scorer = Scorer(scoring_model, RedisFeatureStore(redis_client), producer)
    with TestClient(create_app(lambda: scorer, stream=False)) as c:
        c.producer = producer
        c.store = scorer.store
        yield c


def tx(**kw):
    base = {
        "tx_id": "t1",
        "step": 10,
        "type": "TRANSFER",
        "amount": 250_000.0,
        "name_orig": "C1",
        "name_dest": "D1",
    }
    return base | kw


def test_booster_matches_sklearn_predict_proba(sk_model, scoring_model):
    model, x = sk_model
    expected = model.predict_proba(x.head(200))[:, 1]
    got = [scoring_model.score(row, "TRANSFER") for row in x.head(200).to_dict(orient="records")]
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_score_returns_and_publishes_a_decision(client):
    r = client.post("/score", json=tx())
    assert r.status_code == 200
    decision = Decision(**r.json())
    assert decision.model_version == "7" and 0 <= decision.score <= 1
    assert client.producer.messages == [("decisions", "t1", r.json())]


def test_http_scoring_reads_but_does_not_update_state(client):
    client.store.process(Transaction(**tx(tx_id="t0", step=5)))  # what the worker would do
    before = client.store.load(Transaction(**tx()))
    client.post("/score", json=tx())
    assert client.store.load(Transaction(**tx())) == before


def test_out_of_scope_types_are_accepted_by_rule(client):
    r = client.post("/score", json=tx(type="PAYMENT", amount=1e9))
    assert r.json()["score"] == 0.0 and r.json()["action"] == "accept"


def test_invalid_transaction_is_rejected(client):
    assert client.post("/score", json=tx(amount=-5)).status_code == 422


def test_stream_and_http_paths_agree(client):
    """Same features -> same score whether they come from Redis (HTTP) or the enriched topic."""
    state_tx = Transaction(**tx(tx_id="t0", step=5, amount=10.0))
    client.store.process(state_tx)
    probe = Transaction(**tx())
    http = client.post("/score", json=probe.model_dump()).json()
    enriched = EnrichedTransaction(transaction=probe, features=client.store.features(probe))
    stream = client.app.state.scorer.score_enriched(enriched.model_dump_json().encode())
    assert stream.score == http["score"] and stream.action == http["action"]


def test_health_and_model_endpoints(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "7"}
    assert client.get("/model").json()["thresholds"] == {"review": 0.3, "block": 0.8}


def test_metrics_are_exposed_after_a_decision(client):
    client.post("/score", json=tx(tx_id="m1"))
    body = client.get("/metrics/").text
    assert 'fraud_decisions_total{action="' in body and 'path="http"' in body
    assert "fraud_scoring_latency_seconds_bucket" in body
    assert "fraud_model_version 7.0" in body
