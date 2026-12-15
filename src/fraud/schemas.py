"""Message contracts shared by every service.

A single Pydantic model per message keeps the generator, the feature worker and the scoring API
in agreement on field names and types. A malformed message fails loudly at the boundary instead
of producing a silent NaN feature further down the pipeline.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TxType(StrEnum):
    """PaySim transaction types."""

    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class Transaction(BaseModel):
    """One payment as published on the `transactions` topic.

    `step` is PaySim's clock (1 step = 1 simulated hour). Balance columns are optional because
    one of the two model variants deliberately ignores them (see README, "balance shortcut").
    `is_fraud` is the label: carried for offline evaluation, never used as a feature.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tx_id: str
    step: int = Field(ge=0)
    type: TxType
    amount: float = Field(ge=0)
    name_orig: str
    name_dest: str
    oldbalance_org: float | None = None
    newbalance_orig: float | None = None
    oldbalance_dest: float | None = None
    newbalance_dest: float | None = None
    is_fraud: int | None = Field(default=None, ge=0, le=1)


class Action(StrEnum):
    """Three-way decision: the grey zone goes to manual review instead of a hard block."""

    ACCEPT = "accept"
    REVIEW = "review"
    BLOCK = "block"


class Decision(BaseModel):
    """Scoring result as published on the `decisions` topic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tx_id: str
    score: float = Field(ge=0, le=1)
    action: Action
    model_version: str
    latency_ms: float = Field(ge=0)


class EnrichedTransaction(BaseModel):
    """Message on `transactions.enriched`: the transaction and its features.

    The worker computes the features *before* folding the transaction into the state, in the same
    step, and ships them with it. The scorer uses them as-is instead of re-reading Redis, which
    would race with the worker (it could see the state already updated with this very
    transaction: a leak of the current event into its own features).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction: Transaction
    features: dict[str, float]
