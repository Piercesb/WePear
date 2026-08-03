"""Ventures: the arms of the portfolio.

A venture is one way of converting operator-hours and capital into cash, plus an
honest statement of how uncertain each step of that conversion is. The engine
never asks "will this work" — it asks "how much does an hour here pay, how wide
is the error bar, and how fast do I find out I'm wrong".

Every venture carries an ``evidence`` label. That label is not decoration: it
sets how much the simulator trusts the numbers next to it. A venture whose
priors you invented over coffee is simulated with far wider spread than one
where you have actually closed three deals, so the plan naturally favours the
things you have evidence for until you go and gather more.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .economics import UnitEconomics
from .rng import lognormal_mean

# How many pseudo-observations each evidence level is worth. Feeds the Beta
# concentration on rates and widens/narrows lognormal spreads.
EVIDENCE_STRENGTH = {
    "guess": 3.0,       # you made it up. Plausible, unvalidated.
    "anecdote": 10.0,   # a friend did it, or you did it once.
    "observed": 30.0,   # you have your own repeated data.
    "measured": 80.0,   # you have enough of your own data to be boring about it.
}

# Multiplier on prior spread by evidence level. Guesses get stretched.
EVIDENCE_SPREAD = {
    "guess": 1.6,
    "anecdote": 1.3,
    "observed": 1.0,
    "measured": 0.85,
}

VALID_MODELS = {"service", "retainer", "product"}


@dataclass(frozen=True)
class Venture:
    id: str
    name: str
    category: str
    thesis: str
    model: str

    # -- acquisition ----------------------------------------------------
    leads_per_sales_hour: float
    """Qualified conversations generated per hour of outbound, at capability 1.0."""
    close_rate_mean: float
    sales_cycle_weeks: float
    """Lag from 'they said yes' to 'money is in the account'."""

    # -- value ----------------------------------------------------------
    deal_value_p10: float
    deal_value_p90: float

    # -- delivery -------------------------------------------------------
    delivery_hours_p10: float
    delivery_hours_p90: float
    variable_cost_ratio: float
    """Fraction of revenue spent on tools, compute, subcontractors, fees."""

    # -- recurring (retainer / product) ---------------------------------
    monthly_churn_mean: float = 0.0

    # -- cost to start --------------------------------------------------
    setup_hours: float = 0.0
    setup_capital: float = 0.0
    fixed_monthly_cost: float = 0.0

    # -- capacity limits ------------------------------------------------
    max_active_deals: int = 3
    min_hours_per_week: float = 4.0
    """Below this the venture does not function at all — a half-staffed sales
    motion generates no pipeline, it just burns the hours."""

    # -- what it takes --------------------------------------------------
    required_skills: dict[str, float] = field(default_factory=dict)

    # -- meta -----------------------------------------------------------
    evidence: str = "guess"
    zero_percent_score: float = 0.0
    """Jeff Dean's test, scored 0-1: how far into the zone where today's
    general-purpose models fail outright does this venture sit? High scores mean
    defensible margin, because the buyer cannot replace you by pasting their
    problem into a chat window. Low scores mean commodity pricing and fast
    erosion — which is survivable for short cash work and fatal for anything you
    intend to still be selling in a year."""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.model not in VALID_MODELS:
            raise ValueError(f"{self.id}: model must be one of {sorted(VALID_MODELS)}")
        if self.evidence not in EVIDENCE_STRENGTH:
            raise ValueError(f"{self.id}: unknown evidence level {self.evidence!r}")
        if self.deal_value_p10 <= 0 or self.deal_value_p90 < self.deal_value_p10:
            raise ValueError(f"{self.id}: deal value interval is invalid")
        if self.delivery_hours_p10 <= 0 or self.delivery_hours_p90 < self.delivery_hours_p10:
            raise ValueError(f"{self.id}: delivery hours interval is invalid")
        if not 0.0 <= self.variable_cost_ratio < 1.0:
            raise ValueError(f"{self.id}: variable_cost_ratio must be in [0, 1)")
        if not 0.0 <= self.close_rate_mean <= 1.0:
            raise ValueError(f"{self.id}: close_rate_mean must be in [0, 1]")
        if self.is_recurring and not 0.0 < self.monthly_churn_mean < 1.0:
            raise ValueError(f"{self.id}: recurring ventures need churn in (0, 1)")

    # -- derived --------------------------------------------------------

    @property
    def is_recurring(self) -> bool:
        return self.model in ("retainer", "product")

    @property
    def prior_strength(self) -> float:
        return EVIDENCE_STRENGTH[self.evidence]

    @property
    def spread_multiplier(self) -> float:
        return EVIDENCE_SPREAD[self.evidence]

    @property
    def expected_deal_value(self) -> float:
        return lognormal_mean(self.deal_value_p10, self.deal_value_p90)

    @property
    def expected_delivery_hours(self) -> float:
        return lognormal_mean(self.delivery_hours_p10, self.delivery_hours_p90)

    def naive_hourly(self) -> float:
        """Back-of-envelope profit per hour, ignoring sales cost and capability.

        Useful only as a sanity check against the simulator. It is always
        optimistic — often by 2-4x — because it prices delivery hours and
        forgets that finding the work is most of the job.
        """
        gross = self.expected_deal_value * (1 - self.variable_cost_ratio)
        return gross / max(self.expected_delivery_hours, 1e-9)

    def unit_economics(self, sales_hours_per_deal: float, hourly_opportunity_cost: float) -> UnitEconomics:
        """Per-deal economics with your own time priced into CAC.

        Pricing your time into CAC is not an accounting nicety. If you do not,
        every venture looks profitable, because the largest input is free.
        """
        value = self.expected_deal_value
        if self.is_recurring:
            arpu = value
            lifetime = 1.0 / self.monthly_churn_mean
            serve_cost = (
                value * self.variable_cost_ratio
                + (self.expected_delivery_hours / max(lifetime, 1.0)) * hourly_opportunity_cost
            )
        else:
            # A one-off project is a "customer" with a one-month lifetime.
            arpu = value
            serve_cost = (
                value * self.variable_cost_ratio
                + self.expected_delivery_hours * hourly_opportunity_cost
            )
        cac = sales_hours_per_deal * hourly_opportunity_cost
        churn = self.monthly_churn_mean if self.is_recurring else 1.0
        return UnitEconomics(
            arpu=arpu,
            variable_cost=serve_cost,
            acquisition_cost=cac,
            monthly_churn=churn,
        )

    def expected_sales_hours_per_deal(self, capability: float = 1.0) -> float:
        """Hours of outbound needed, on average, to land one deal."""
        rate = self.leads_per_sales_hour * capability * self.close_rate_mean * capability
        if rate <= 0:
            return float("inf")
        return 1.0 / rate


class VentureCatalog:
    def __init__(self, ventures: list[Venture]) -> None:
        self._by_id = {v.id: v for v in ventures}
        if len(self._by_id) != len(ventures):
            raise ValueError("duplicate venture ids in catalog")

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self):
        return iter(self._by_id.values())

    def __getitem__(self, vid: str) -> Venture:
        return self._by_id[vid]

    def get(self, vid: str) -> Venture | None:
        return self._by_id.get(vid)

    def ids(self) -> list[str]:
        return list(self._by_id)

    def all(self) -> list[Venture]:
        return list(self._by_id.values())

    def filter(self, **predicates) -> "VentureCatalog":
        out = [v for v in self if all(getattr(v, k) == val for k, val in predicates.items())]
        return VentureCatalog(out)

    @classmethod
    def from_json(cls, path: str | Path) -> "VentureCatalog":
        data = json.loads(Path(path).read_text())
        return cls([Venture(**v) for v in data["ventures"]])


def default_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def load_default_catalog() -> VentureCatalog:
    return VentureCatalog.from_json(default_data_dir() / "ventures.json")
