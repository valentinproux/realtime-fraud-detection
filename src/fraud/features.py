"""The single implementation of every feature, used offline (training) and online (streaming).

Two pure functions do all the work:

- `compute(customer, dest, tx)` returns the features of `tx` from the state *before* `tx`;
- `update_state(customer, dest, tx)` returns the state *after* `tx`.

Offline, `replay` runs them over the dataset in event order with an in-memory store. Online, the
feature worker runs the very same functions on state stored in Redis (`fraud.store`). Because the
state only ever contains events processed before the current one, a feature for transaction t can
only use events strictly earlier than t: there is no way to leak the future, even by accident.

Event order is (step, tx_id). PaySim's clock has a one-hour resolution, so two transactions in
the same step share a timestamp; the one earlier in the stream counts as "before".

Windows: an event at time `ts` is inside a window of length W at time `now` iff `now - ts < W`.
State is pruned to the longest window (7 days); pruning is invisible to `compute`, which filters
by time itself, so a store may evict expired state (Redis TTL, offline eviction) safely.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY
MAX_WINDOW = WEEK

TX_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

CUSTOMER_FEATURES = (
    "amount_log",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_24h",
    "amount_ratio_7d",
    "secs_since_last_tx",
    "new_dest",
)
# The EDA showed customer history is empty for 99.85% of PaySim transactions, so recipient-side
# history carries the behavioural signal. The last two are additions to the original feature list.
DEST_FEATURES = ("dest_fan_in_24h", "dest_tx_count_7d", "dest_secs_since_last_tx")
TYPE_FEATURES = tuple(f"type_{t}" for t in TX_TYPES)
FEATURE_NAMES = CUSTOMER_FEATURES + DEST_FEATURES + TYPE_FEATURES

# Value of the "seconds since" features when there is no event in the window: "at least 7 days".
NO_HISTORY_SECS = float(MAX_WINDOW)


class TxLike(Protocol):
    """Anything with these attributes: a `fraud.schemas.Transaction`, a pandas itertuples row."""

    step: int
    type: str
    amount: float
    name_orig: str
    name_dest: str


def event_time(step: int) -> int:
    """PaySim `step` (hours since start) -> seconds."""
    return int(step) * HOUR


@dataclass(slots=True)
class CustomerState:
    """Customer's own transactions in the last 7 days, oldest first: (ts, amount, name_dest)."""

    events: list[tuple[int, float, str]] = field(default_factory=list)

    def to_json(self) -> list:
        return [list(e) for e in self.events]

    @classmethod
    def from_json(cls, data: list) -> CustomerState:
        return cls([(int(ts), float(a), str(d)) for ts, a, d in data])


@dataclass(slots=True)
class DestState:
    """Payments received by a recipient in the last 7 days, oldest first: (ts, name_orig)."""

    events: list[tuple[int, str]] = field(default_factory=list)

    def to_json(self) -> list:
        return [list(e) for e in self.events]

    @classmethod
    def from_json(cls, data: list) -> DestState:
        return cls([(int(ts), str(o)) for ts, o in data])


def _in_window(events: list, now: int, window: int) -> list:
    # `0 <= now - ts` is a guard: in a correctly ordered stream no stored event is later than the
    # current one, but if ordering ever breaks, a future event must not leak into the features.
    return [e for e in events if 0 <= now - e[0] < window]


def compute(customer: CustomerState | None, dest: DestState | None, tx: TxLike) -> dict[str, float]:
    """Features of `tx`, from the state accumulated over strictly earlier transactions."""
    now = event_time(tx.step)
    amount = float(tx.amount)

    c7d = _in_window(customer.events, now, WEEK) if customer else []
    c24h = _in_window(c7d, now, DAY)
    c1h = _in_window(c24h, now, HOUR)
    mean_7d = sum(e[1] for e in c7d) / len(c7d) if c7d else 0.0

    d7d = _in_window(dest.events, now, WEEK) if dest else []
    d24h = _in_window(d7d, now, DAY)

    tx_type = str(tx.type)
    features = {
        "amount_log": math.log1p(amount),
        "tx_count_1h": float(len(c1h)),
        "tx_count_24h": float(len(c24h)),
        "amount_sum_24h": float(sum(e[1] for e in c24h)),
        # 1.0 = "a usual amount for this customer", also the neutral value without history.
        "amount_ratio_7d": amount / mean_7d if mean_7d > 0 else 1.0,
        "secs_since_last_tx": float(now - c7d[-1][0]) if c7d else NO_HISTORY_SECS,
        "new_dest": 0.0 if any(e[2] == tx.name_dest for e in c7d) else 1.0,
        "dest_fan_in_24h": float(len({e[1] for e in d24h})),
        "dest_tx_count_7d": float(len(d7d)),
        "dest_secs_since_last_tx": float(now - d7d[-1][0]) if d7d else NO_HISTORY_SECS,
    }
    for t in TX_TYPES:
        features[f"type_{t}"] = 1.0 if tx_type == t else 0.0
    return features


def update_state(
    customer: CustomerState | None, dest: DestState | None, tx: TxLike
) -> tuple[CustomerState, DestState]:
    """State after `tx`: expired events dropped, `tx` appended. Inputs are not mutated."""
    now = event_time(tx.step)
    c_events = _in_window(customer.events, now, MAX_WINDOW) if customer else []
    d_events = _in_window(dest.events, now, MAX_WINDOW) if dest else []
    c_events.append((now, float(tx.amount), str(tx.name_dest)))
    d_events.append((now, str(tx.name_orig)))
    return CustomerState(c_events), DestState(d_events)


def replay(txs: Iterable[TxLike]) -> Iterator[dict[str, float]]:
    """Offline feature computation: run `compute` then `update_state` over `txs` in order.

    `txs` must be sorted by event time. State that has had no event for 7 days is evicted (the
    offline equivalent of the Redis TTL) so memory stays bounded by one week of activity.
    """
    customers: dict[str, CustomerState] = {}
    dests: dict[str, DestState] = {}
    touched: dict[int, list[tuple[str, str]]] = defaultdict(list)  # step -> keys updated then
    max_window_steps = MAX_WINDOW // HOUR
    current_step = None

    for tx in txs:
        step = int(tx.step)
        if step != current_step:
            if current_step is not None and step < current_step:
                raise ValueError(f"transactions out of order: step {step} after {current_step}")
            for old_step in [s for s in touched if s <= step - max_window_steps]:
                for orig, dst in touched.pop(old_step):
                    _evict(customers, orig, step)
                    _evict(dests, dst, step)
            current_step = step

        customer = customers.get(tx.name_orig)
        dest = dests.get(tx.name_dest)
        yield compute(customer, dest, tx)
        customers[tx.name_orig], dests[tx.name_dest] = update_state(customer, dest, tx)
        touched[step].append((tx.name_orig, tx.name_dest))


def _evict(store: dict, key: str, step: int) -> None:
    state = store.get(key)
    if state is not None and event_time(step) - state.events[-1][0] >= MAX_WINDOW:
        del store[key]
