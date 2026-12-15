"""Metrics and the cost-based three-way decision.

Why these metrics: with ~0.1-1% positives, ROC-AUC is dominated by the mass of easy negatives
and looks good for almost any model. PR-AUC (average precision) and recall at a fixed false
positive rate describe what an operations team actually sees: how many alerts are real, and how
much fraud is caught for a tolerable alert volume.

Why a cost: the best threshold depends on what errors cost, not on a score. A missed fraud costs
its amount; a review costs analyst time; a wrongly blocked customer costs friction that grows with
the amount they could not move. Thresholds are chosen on validation to minimise total cost under
an alert budget (analyst capacity), then applied unchanged to test.

Why the budget and the amount-proportional block cost: with fixed costs only (5 EUR per review,
25 EUR per wrong block), PaySim's fraud amounts (median ~441k) make "flag everything" optimal,
which is useless. In practice the review queue is capacity-bound, so the budget sets the review
threshold and the cost trade-off sets the block threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class CostConfig:
    """Assumptions, in euros. Change them here; thresholds are re-derived automatically."""

    review_cost: float = 5.0  # analyst time for one manual review (the brief's "false alert")
    block_legit_cost: float = 25.0  # blocking a good customer: support call...
    block_legit_rate: float = 0.02  # ...plus churn risk, as a share of the amount blocked
    review_catch_rate: float = 0.9  # share of reviewed frauds actually stopped
    alert_budget: float = 0.01  # at most this share of transactions reviewed or blocked

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_1pct_fpr": float(tpr[fpr <= 0.01].max()),
        "precision_at_50pct_recall": float(precision[recall >= 0.5].max()),
    }


@dataclass(frozen=True)
class Thresholds:
    """score >= block -> block; review <= score < block -> review; else accept."""

    review: float
    block: float

    def decide(self, score: np.ndarray) -> np.ndarray:
        return np.where(score >= self.block, 2, np.where(score >= self.review, 1, 0))


def decision_cost(
    y: np.ndarray, amount: np.ndarray, decision: np.ndarray, cost: CostConfig
) -> np.ndarray:
    """Per-transaction cost of decisions (0 accept, 1 review, 2 block)."""
    fraud = y == 1
    return np.select(
        [decision == 0, decision == 1, decision == 2],
        [
            np.where(fraud, amount, 0.0),
            cost.review_cost + np.where(fraud, (1 - cost.review_catch_rate) * amount, 0.0),
            np.where(fraud, 0.0, cost.block_legit_cost + cost.block_legit_rate * amount),
        ],
    )


def _candidate_thresholds(score: np.ndarray, n: int = 300) -> np.ndarray:
    # Dense in the top of the distribution, where decisions are made.
    q = 1 - np.logspace(-5, 0, n)
    return np.unique(np.concatenate([np.quantile(score, q), [np.inf]]))


def fit_thresholds(
    y: np.ndarray, amount: np.ndarray, score: np.ndarray, cost: CostConfig
) -> Thresholds:
    """Exhaustive search of (review, block) pairs minimising total cost within the alert budget.

    For a threshold t, everything with score >= t is "above". With cumulative sums over the
    sorted scores, the cost of any pair is O(1), so all pairs are evaluated at once.
    """
    t = _candidate_thresholds(score)
    order = np.argsort(score)
    s, fraud = score[order], (y[order] == 1)
    fraud_amt = np.where(fraud, amount[order], 0.0)
    legit = (~fraud).astype(float)
    legit_amt = np.where(fraud, 0.0, amount[order])

    def above(values: np.ndarray) -> np.ndarray:
        tail = np.concatenate([np.cumsum(values[::-1])[::-1], [0.0]])
        return tail[np.searchsorted(s, t, side="left")]

    n_above = above(np.ones_like(s))
    amt_above = above(fraud_amt)
    legit_above = above(legit)
    legit_amt_above = above(legit_amt)
    total_fraud_amt = fraud_amt.sum()

    r, b = np.meshgrid(np.arange(len(t)), np.arange(len(t)), indexing="ij")  # review, block
    valid = (t[r] <= t[b]) & (n_above[r] <= cost.alert_budget * len(s))
    review_n = n_above[r] - n_above[b]
    review_amt = amt_above[r] - amt_above[b]
    total = (
        legit_above[b] * cost.block_legit_cost
        + legit_amt_above[b] * cost.block_legit_rate
        + review_n * cost.review_cost
        + review_amt * (1 - cost.review_catch_rate)
        + (total_fraud_amt - amt_above[r])
    )
    total = np.where(valid, total, np.inf)
    i, j = np.unravel_index(np.argmin(total), total.shape)
    return Thresholds(review=float(t[i]), block=float(t[j]))


def cost_report(
    y: np.ndarray, amount: np.ndarray, score: np.ndarray, th: Thresholds, cost: CostConfig
) -> dict[str, float]:
    decision = th.decide(score)
    fraud = y == 1
    total = float(decision_cost(y, amount, decision, cost).sum())
    accept_all = float(amount[fraud].sum())
    stopped = np.where(decision == 2, 1.0, np.where(decision == 1, cost.review_catch_rate, 0.0))
    return {
        "cost_eur": total,
        "cost_accept_all_eur": accept_all,
        "cost_saved_pct": 1 - total / accept_all,
        "fraud_amount_stopped_pct": float((stopped * amount)[fraud].sum() / amount[fraud].sum()),
        "review_rate": float((decision == 1).mean()),
        "block_rate": float((decision == 2).mean()),
        "fraud_recall_review_or_block": float((decision[fraud] > 0).mean()),
        "legit_flagged_rate": float((decision[~fraud] > 0).mean()),
    }
