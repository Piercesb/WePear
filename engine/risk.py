"""Fortitude: the rules that decide in advance what you will do when it goes wrong.

The brief asked for an engine "built in fortitude". Fortitude is not optimism
and it is not grit. It is the property of continuing to function when the
forecast is wrong — and the forecast will be wrong, because it was built out of
priors that somebody invented.

Concretely that means three things, and this module is all three:

*   **Pre-commitment.** Kill criteria are written down with dates attached
    *before* the venture starts. A venture is killed because it missed a
    checkpoint set in week one, not because you felt discouraged in week
    fourteen — and equally, it survives a bad fortnight because the checkpoint
    said it could. Deciding in the moment is how sunk cost wins.
*   **Survival before optimisation.** Ruin is absorbing. There is no expected
    value large enough to justify a plan that ends the game in month four,
    because the plan does not get to collect month six.
*   **Concentration limits.** A plan whose whole result rests on one venture is
    not a plan, it is a bet with extra steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from .allocator import AllocationCandidate
from .economics import UnitEconomics
from .forecast import ForecastResult, Resources
from .ventures import Venture, VentureCatalog


class Severity(IntEnum):
    INFO = 0
    WARN = 1
    BLOCK = 2
    """BLOCK means do not start this plan as written."""


@dataclass(frozen=True)
class Violation:
    severity: Severity
    code: str
    message: str
    action: str

    def __str__(self) -> str:
        return f"[{self.severity.name}] {self.code}: {self.message} -> {self.action}"


@dataclass
class RiskPolicy:
    """The limits. Set them once, while calm."""

    max_ruin: float = 0.10
    """Tolerated probability of running the cash balance negative."""
    max_p_loss: float = 0.35
    min_runway_months: float = 3.0
    max_concentration: float = 0.70
    """Largest share of expected profit permitted from a single venture."""
    max_capital_at_risk: float = 0.35
    """Fraction of starting capital that may be committed to setup costs."""
    min_ltv_cac: float = 3.0
    max_payback_months: float = 3.0
    first_cash_deadline_week: int = 8
    """If nothing has been collected by here, the thesis is wrong somewhere."""
    kill_after_zero_weeks: int = 6
    """Consecutive weeks of a staffed venture producing no won deals."""
    min_p_goal_to_commit: float = 0.20
    """Below this, the plan is not a plan — go change an input first."""


# ---------------------------------------------------------------------------
# Plan-time checks
# ---------------------------------------------------------------------------


def evaluate_plan(
    candidate: AllocationCandidate,
    catalog: VentureCatalog,
    resources: Resources,
    policy: RiskPolicy | None = None,
) -> list[Violation]:
    """Check a proposed plan against the policy, before any money is spent."""
    p = policy or RiskPolicy()
    result = candidate.result
    out: list[Violation] = []

    if result.p_ruin > p.max_ruin:
        out.append(Violation(
            Severity.BLOCK, "RUIN",
            f"probability of running out of cash is {result.p_ruin:.1%}, "
            f"above the {p.max_ruin:.0%} limit",
            "cut personal burn, raise starting capital, or shift hours to a "
            "venture that collects sooner — ruin ends the plan, it does not just dent it",
        ))

    if result.p_loss > p.max_p_loss:
        out.append(Violation(
            Severity.WARN, "LOSS",
            f"{result.p_loss:.1%} of futures end below break-even",
            "check that setup capital and fixed costs are not front-loaded into "
            "months where nothing has collected yet",
        ))

    runway = _runway_months(resources)
    if runway < p.min_runway_months:
        out.append(Violation(
            Severity.BLOCK, "RUNWAY",
            f"runway is {runway:.1f} months, below the {p.min_runway_months:.1f} minimum",
            "a short runway forces you to accept the first bad deal offered, which "
            "is a more reliable way to miss the goal than any modelling error",
        ))

    setup_total = sum(catalog[v].setup_capital for v in candidate.allocation.active())
    if resources.starting_capital > 0:
        at_risk = setup_total / resources.starting_capital
        if at_risk > p.max_capital_at_risk:
            out.append(Violation(
                Severity.WARN, "CAPITAL",
                f"setup costs commit {at_risk:.0%} of starting capital "
                f"(${setup_total:,.0f})",
                f"stage the spend — bring each venture up only after the previous "
                f"one has collected, keeping the at-risk share under "
                f"{p.max_capital_at_risk:.0%}",
            ))

    conc = _concentration(result, candidate)
    if conc.share > p.max_concentration and len(candidate.allocation.active()) > 1:
        out.append(Violation(
            Severity.WARN, "CONCENTRATION",
            f"{conc.share:.0%} of expected profit comes from '{conc.venture_id}'",
            "the other ventures are decoration at this weighting; either commit to "
            "the concentration deliberately or move real hours to a second arm",
        ))

    if result.p_goal < p.min_p_goal_to_commit:
        out.append(Violation(
            Severity.WARN, "GOAL",
            f"probability of hitting the goal is {result.p_goal:.1%}",
            "no reshuffling of hours fixes this — the binding constraint is an "
            "input. Run the skill gap analysis, raise prices, or extend the horizon",
        ))

    if result.wasted_hours > 20:
        out.append(Violation(
            Severity.WARN, "THIN",
            f"about {result.wasted_hours:.0f} hours are wasted below minimum "
            "viable staffing",
            "drop a venture and give its hours to the survivors — a venture staffed "
            "under its minimum returns nothing at all, not a reduced amount",
        ))

    median_first = result.median_first_cash_week
    if median_first is not None and median_first > p.first_cash_deadline_week:
        out.append(Violation(
            Severity.INFO, "SLOW_CASH",
            f"median first cash arrives in week {median_first:.0f}",
            "add a fast-closing, small-scope offer so something collects before "
            "the reserve is tested",
        ))

    return sorted(out, key=lambda v: -v.severity)


@dataclass
class _Concentration:
    venture_id: str
    share: float


def _concentration(result: ForecastResult, candidate: AllocationCandidate) -> _Concentration:
    profits = {
        vid: max(result.venture_profit(vid), 0.0)
        for vid in candidate.allocation.active()
    }
    total = sum(profits.values())
    if total <= 0:
        return _Concentration("", 0.0)
    vid = max(profits, key=lambda k: profits[k])
    return _Concentration(vid, profits[vid] / total)


def _runway_months(resources: Resources) -> float:
    if resources.monthly_personal_burn <= 0:
        return float("inf")
    return resources.starting_capital / resources.monthly_personal_burn


# ---------------------------------------------------------------------------
# Kill criteria
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KillCriterion:
    week: int
    metric: str
    threshold: float
    description: str

    def __str__(self) -> str:
        return f"week {self.week}: {self.description}"


@dataclass
class VentureCharter:
    """The written contract with yourself for one venture.

    Write it before you start. Read it on the checkpoint week. Do what it says.

    The point of a charter is to take the kill decision away from the version of
    you who has already sunk sixty hours into the venture and would very much
    like it to work.
    """

    venture_id: str
    name: str
    start_week: int
    hours_per_week: float
    criteria: list[KillCriterion] = field(default_factory=list)
    thesis: str = ""

    def due_at(self, week: int) -> list[KillCriterion]:
        return [c for c in self.criteria if c.week == week]


def build_charter(
    v: Venture,
    hours_per_week: float,
    start_week: int = 1,
    policy: RiskPolicy | None = None,
) -> VentureCharter:
    """Derive dated checkpoints from the venture's own priors.

    The dates are not round numbers picked for tidiness — they come from the
    venture's sales cycle and expected sales-hours-per-deal. A venture with a
    six-week sales cycle gets a later first checkpoint than one with a two-week
    cycle, because judging it earlier would be judging noise.
    """
    p = policy or RiskPolicy()
    cycle = max(v.sales_cycle_weeks, 1.0)

    # Enough outbound hours to expect ~1 deal, converted to weeks at this staffing.
    hours_per_deal = v.expected_sales_hours_per_deal(0.7)
    weeks_to_expected_deal = min(
        20.0, hours_per_deal / max(hours_per_week * 0.5, 1.0)
    )

    criteria = [
        KillCriterion(
            week=start_week + int(round(cycle)),
            metric="conversations",
            threshold=5,
            description=(
                "at least 5 qualified conversations held. Below this the problem is "
                "the list or the message, not the offer — fix outbound before "
                "touching anything else"
            ),
        ),
        KillCriterion(
            week=start_week + int(round(cycle * 2)),
            metric="proposals",
            threshold=2,
            description=(
                "at least 2 proposals out. Conversations that never become proposals "
                "mean you are talking to people who cannot buy"
            ),
        ),
        KillCriterion(
            week=start_week + int(round(max(weeks_to_expected_deal, cycle * 2.5))),
            metric="deals_won",
            threshold=1,
            description=(
                "first deal signed. Missing this is the honest kill point: you have "
                "now spent more hours than the model says one deal should cost"
            ),
        ),
        KillCriterion(
            week=start_week + p.first_cash_deadline_week,
            metric="cash_collected",
            threshold=1,
            description=(
                "money actually in the account. A signed deal that has not paid is "
                "not revenue, and treating it as such is how solvent-looking "
                "businesses run out of cash"
            ),
        ),
        KillCriterion(
            week=start_week + 12,
            metric="profit_per_hour",
            threshold=round(v.naive_hourly() * 0.35, 2),
            description=(
                f"realised profit per hour above ${v.naive_hourly() * 0.35:,.0f}. "
                "The 35% haircut on the naive rate is not pessimism — it is what "
                "sales and admin time actually cost"
            ),
        ),
    ]
    return VentureCharter(
        venture_id=v.id,
        name=v.name,
        start_week=start_week,
        hours_per_week=hours_per_week,
        criteria=sorted(criteria, key=lambda c: c.week),
        thesis=v.thesis,
    )


def check_unit_economics(
    v: Venture,
    sales_hours_per_deal: float,
    hourly_opportunity_cost: float,
    policy: RiskPolicy | None = None,
) -> tuple[UnitEconomics, list[Violation]]:
    """Unit-economics gate, with your own time priced into CAC."""
    p = policy or RiskPolicy()
    ue = v.unit_economics(sales_hours_per_deal, hourly_opportunity_cost)
    out = [
        Violation(
            Severity.BLOCK if "negative contribution" in reason else Severity.WARN,
            "UNIT_ECONOMICS",
            f"{v.name}: {reason}",
            "raise price, cut delivery hours, or narrow scope — volume makes a "
            "bad unit economic worse, never better",
        )
        for reason in ue.reasons_against(p.min_ltv_cac, p.max_payback_months)
    ]
    return ue, out
