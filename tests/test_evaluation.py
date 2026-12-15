import itertools

import numpy as np
import pytest

from fraud.evaluation import (
    CostConfig,
    Thresholds,
    _candidate_thresholds,
    cost_report,
    decision_cost,
    fit_thresholds,
    ranking_metrics,
)

COST = CostConfig(review_cost=5, block_legit_cost=25, block_legit_rate=0.02, review_catch_rate=0.9)


def toy(n=2_000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    score = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    amount = rng.lognormal(5, 1.5, n)
    return y, amount, score


def test_decision_cost_matches_definition():
    y = np.array([1, 0, 1, 0, 1, 0])
    amount = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    decision = np.array([0, 0, 1, 1, 2, 2])
    assert decision_cost(y, amount, decision, COST) == pytest.approx([100, 0, 15, 5, 0, 27])


def test_fit_thresholds_is_the_brute_force_optimum():
    y, amount, score = toy()
    th = fit_thresholds(y, amount, score, COST)
    best = fit_cost = decision_cost(y, amount, th.decide(score), COST).sum()
    for r, b in itertools.combinations_with_replacement(_candidate_thresholds(score), 2):
        decision = Thresholds(min(r, b), max(r, b)).decide(score)
        if (decision > 0).mean() <= COST.alert_budget:
            best = min(best, decision_cost(y, amount, decision, COST).sum())
    assert fit_cost == pytest.approx(best)


def test_costly_blocking_pushes_decisions_to_review():
    y, amount, score = toy()
    cheap_block = fit_thresholds(y, amount, score, CostConfig(block_legit_cost=1, alert_budget=1.0))
    dear_block = fit_thresholds(
        y, amount, score, CostConfig(block_legit_cost=10_000, alert_budget=1.0)
    )
    assert (dear_block.decide(score) == 2).sum() < (cheap_block.decide(score) == 2).sum()


def test_reports_are_consistent():
    y, amount, score = toy()
    th = fit_thresholds(y, amount, score, COST)
    report = cost_report(y, amount, score, th, COST)
    assert report["cost_eur"] <= report["cost_accept_all_eur"]
    assert 0 <= report["review_rate"] + report["block_rate"] <= 1
    metrics = ranking_metrics(y, score)
    assert 0 < metrics["pr_auc"] <= 1 and metrics["roc_auc"] > 0.9


def test_alert_budget_is_respected_on_the_fitting_set():
    y, amount, score = toy()
    for budget in (0.005, 0.02, 0.1):
        cfg = CostConfig(alert_budget=budget)
        th = fit_thresholds(y, amount, score, cfg)
        assert (th.decide(score) > 0).mean() <= budget
