"""The ledger: what actually happened, append-only.

Everything else in this engine is a belief. This is the only module that deals
in facts, and it is therefore the only one that can make the beliefs less wrong.

Append-only and never edited, on purpose. The temptation when a week goes badly
is to go back and adjust what you "meant" to forecast. An immutable log makes
that impossible, which is the point: a calibration score computed from a log you
can edit measures nothing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from .allocator import BeliefState

EVENT_TYPES = {
    "hours",      # time spent on a venture
    "lead",       # a qualified conversation happened
    "proposal",   # a proposal went out
    "win",        # a deal was signed (not yet paid)
    "loss",       # a deal was explicitly lost
    "cash_in",    # money arrived
    "cash_out",   # money left
    "forecast",   # a prediction, for later scoring
    "outcome",    # the resolution of a prediction
    "kill",       # a venture was stopped
    "note",
}


@dataclass
class Event:
    type: str
    venture_id: str = ""
    week: int = 0
    amount: float = 0.0
    hours: float = 0.0
    note: str = ""
    ref: str = ""
    """Free-form key linking a forecast to its outcome."""
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(
                f"unknown event type {self.type!r}; expected one of {sorted(EVENT_TYPES)}"
            )


@dataclass
class VentureActuals:
    venture_id: str
    hours: float = 0.0
    cash_in: float = 0.0
    cash_out: float = 0.0
    leads: int = 0
    proposals: int = 0
    wins: int = 0
    losses: int = 0
    first_cash_week: int | None = None
    killed_week: int | None = None

    @property
    def profit(self) -> float:
        return self.cash_in - self.cash_out

    @property
    def profit_per_hour(self) -> float | None:
        if self.hours <= 0:
            return None
        return self.profit / self.hours

    @property
    def close_rate(self) -> float | None:
        decided = self.wins + self.losses
        return self.wins / decided if decided > 0 else None

    @property
    def leads_per_hour(self) -> float | None:
        return self.leads / self.hours if self.hours > 0 else None


@dataclass
class LiveState:
    """Reality, reconstructed from the log."""

    ventures: dict[str, VentureActuals] = field(default_factory=dict)
    cash_in: float = 0.0
    cash_out: float = 0.0
    hours: float = 0.0
    current_week: int = 0

    @property
    def net_profit(self) -> float:
        return self.cash_in - self.cash_out

    def actuals(self, vid: str) -> VentureActuals:
        return self.ventures.setdefault(vid, VentureActuals(venture_id=vid))

    def pace(self, goal: float, horizon_weeks: int = 26) -> dict:
        """Where you are against where you need to be.

        ``required_weekly_from_here`` is the number to look at. It rises every
        week you underperform, and watching it climb is a far earlier warning
        than watching the cumulative total rise.
        """
        weeks_left = max(horizon_weeks - self.current_week, 0)
        remaining = max(goal - self.net_profit, 0.0)
        return {
            "week": self.current_week,
            "weeks_left": weeks_left,
            "banked": round(self.net_profit, 2),
            "remaining": round(remaining, 2),
            "required_weekly_from_here": (
                round(remaining / weeks_left, 2) if weeks_left > 0 else None
            ),
            "pace_ratio": (
                round(
                    (self.net_profit / max(self.current_week, 1))
                    / max(goal / horizon_weeks, 1e-9),
                    3,
                )
                if self.current_week > 0
                else None
            ),
            "on_track": self.net_profit >= goal * (self.current_week / horizon_weeks)
            if horizon_weeks > 0
            else False,
        }


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, event: Event) -> Event:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(asdict(event)) + "\n")
        return event

    def extend(self, events: Iterable[Event]) -> None:
        for e in events:
            self.append(e)

    def events(self) -> Iterator[Event]:
        if not self.path.exists():
            return iter(())
        out = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            out.append(Event(**json.loads(line)))
        return iter(out)

    def replay(self) -> LiveState:
        state = LiveState()
        for e in self.events():
            state.current_week = max(state.current_week, e.week)
            if e.type == "note" or e.type in ("forecast", "outcome"):
                continue
            va = state.actuals(e.venture_id) if e.venture_id else None
            if e.type == "hours":
                state.hours += e.hours
                if va:
                    va.hours += e.hours
            elif e.type == "cash_in":
                state.cash_in += e.amount
                if va:
                    va.cash_in += e.amount
                    if va.first_cash_week is None:
                        va.first_cash_week = e.week
            elif e.type == "cash_out":
                state.cash_out += e.amount
                if va:
                    va.cash_out += e.amount
            elif e.type == "lead" and va:
                va.leads += 1
            elif e.type == "proposal" and va:
                va.proposals += 1
            elif e.type == "win" and va:
                va.wins += 1
            elif e.type == "loss" and va:
                va.losses += 1
            elif e.type == "kill" and va:
                va.killed_week = e.week
        return state


def update_beliefs(beliefs: BeliefState, state: LiveState) -> BeliefState:
    """Fold observed profit-per-hour into the posteriors.

    This is the loop that closes. Priors were guesses; after a few weeks of real
    hours and real invoices the posteriors move toward what is actually
    happening, the allocator's Thompson draws shift with them, and next week's
    plan differs from last week's *because of evidence* rather than because of
    mood.
    """
    for vid, actual in state.ventures.items():
        if actual.hours <= 0:
            continue
        beliefs.observe(vid, actual.profit, actual.hours)
    return beliefs


def observed_rates(state: LiveState) -> dict[str, dict]:
    """Realised funnel metrics per venture, for comparison against priors.

    The comparison is the useful part. If your prior said 0.5 leads per outbound
    hour and you are getting 0.12, no amount of reallocating hours will save the
    plan — the input is wrong, and the engine should say so rather than
    optimising around a fiction.
    """
    out = {}
    for vid, a in state.ventures.items():
        out[vid] = {
            "hours": round(a.hours, 1),
            "leads_per_hour": round(a.leads_per_hour, 3) if a.leads_per_hour else None,
            "close_rate": round(a.close_rate, 3) if a.close_rate is not None else None,
            "profit_per_hour": (
                round(a.profit_per_hour, 2) if a.profit_per_hour is not None else None
            ),
            "wins": a.wins,
            "banked": round(a.profit, 2),
        }
    return out


def week_of(start: date, today: date | None = None) -> int:
    """Convert a calendar date to a 1-indexed campaign week."""
    today = today or date.today()
    return max(1, (today - start).days // 7 + 1)
