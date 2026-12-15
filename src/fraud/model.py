"""Load the registered model and score one transaction fast.

The model is fetched from the MLflow registry by alias (`fraud-detector@champion`), together with
the metadata the trainer stored as version tags: feature order, scope and decision thresholds.
Serving therefore cannot drift from training: the thresholds travel with the model version.

Scoring calls the LightGBM booster directly on a numpy row with one thread. Going through
`mlflow.pyfunc` or the scikit-learn wrapper costs a pandas DataFrame per call and OpenMP thread
start-up, which is milliseconds for a single row.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from fraud.evaluation import Thresholds
from fraud.schemas import Action

log = logging.getLogger(__name__)

_ACTIONS = (Action.ACCEPT, Action.REVIEW, Action.BLOCK)


@dataclass(frozen=True)
class ScoringModel:
    version: str
    features: tuple[str, ...]
    scope_types: tuple[str, ...]
    thresholds: Thresholds
    booster: lgb.Booster

    def score(self, features: Mapping[str, float], tx_type: str) -> float:
        """Fraud probability. Out-of-scope types (no fraud in PaySim) are accepted by rule."""
        if str(tx_type) not in self.scope_types:
            return 0.0
        row = np.array([[features[f] for f in self.features]], dtype=np.float64)
        return float(self.booster.predict(row, num_threads=1)[0])

    def decide(self, score: float) -> Action:
        return _ACTIONS[int(self.thresholds.decide(np.array([score]))[0])]


def load_from_registry(tracking_uri: str, name: str, alias: str) -> ScoringModel:
    import mlflow  # heavy import, only needed when loading from the registry

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(name, alias)
    sk_model = mlflow.lightgbm.load_model(f"models:/{name}/{mv.version}")
    tags = mv.tags
    model = ScoringModel(
        version=str(mv.version),
        features=tuple(json.loads(tags["features"])),
        scope_types=tuple(json.loads(tags["scope_types"])),
        thresholds=Thresholds(
            review=float(tags["threshold_review"]), block=float(tags["threshold_block"])
        ),
        booster=sk_model.booster_,
    )
    log.info("loaded %s v%s (@%s), %d features", name, model.version, alias, len(model.features))
    return model
