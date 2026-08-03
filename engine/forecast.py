"""Monte Carlo forecaster: the portfolio, simulated week by week.

Two kinds of uncertainty are modelled here, and keeping them apart is what makes
the output worth reading:

*   **Parameter uncertainty** — you do not know your true close rate. Drawn once
    at the start of each path and held fixed for that path's whole six months.
*   **Outcome noise** — even at a known close rate, this week's leads are a coin
    flip. Drawn fresh every week.

Collapsing them (the usual mistake) makes the distribution far too narrow,
because averaging over weeks quietly averages away the thing you are actually
unsure about. The result reads as confident and is wrong in the one direction
that costs money.

The output is never a number. It is a distribution, and the number worth acting
on is ``p_goal`` — the fraction of futures in which you actually banked it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .economics import WEEKS_PER_MONTH
from .rng import Rng, fraction_at_least, lognormal_params, mean, percentile
from .skills import SkillProfile, capability
from .ventures import Venture, VentureCatalog

DEFAULT_HORIZON_WEEKS = 26


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Resources:
    """What you actually have to spend."""

    hours_per_week: float = 40.0
    starting_capital: float = 10_000.0
    monthly_personal_burn: float = 0.0
    """Living costs the venture has to cover. Setting this to zero is a choice
    to measure gross output rather than survival; the ruin figures then mean
    nothing."""
    min_cash_reserve: float = 2_000.0
    """Below this you are not bankrupt, but you are making decisions from fear,
    which is empirically worse than being slightly poorer with a buffer."""

    @property
    def weekly_burn(self) -> float:
        return self.monthly_personal_burn / WEEKS_PER_MONTH


@dataclass
class SimConfig:
    horizon_weeks: int = DEFAULT_HORIZON_WEEKS
    paths: int = 2_000
    seed: int = 20260803
    goal: float = 100_000.0
    optimism_haircut: float = 1.0
    """Multiplier on lead and close rates, supplied by the calibration module.
    Starts at 1.0 and drops as your own logged results come in below forecast.
    A value of 0.7 means 'historically you have been 30% optimistic about
    getting to yes', and it is applied to both funnel stages, so it compounds."""


@dataclass
class Allocation:
    """Hours per week committed to each venture."""

    hours: dict[str, float] = field(default_factory=dict)

    def total(self) -> float:
        return sum(self.hours.values())

    def active(self) -> list[str]:
        return [v for v, h in self.hours.items() if h > 0]

    def normalised_to(self, budget: float) -> "Allocation":
        t = self.total()
        if t <= 0 or t <= budget:
            return Allocation(dict(self.hours))
        scale = budget / t
        return Allocation({k: v * scale for k, v in self.hours.items()})


# ---------------------------------------------------------------------------
# Per-path venture state
# ---------------------------------------------------------------------------


@dataclass
class _Deal:
    remaining_hours: float
    value: float
    weeks_to_cash: float


@dataclass
class _Lead:
    weeks_to_decision: float


@dataclass
class _Client:
    """One retainer relationship: books revenue monthly, eats hours weekly.

    Tracked individually rather than as an aggregate MRR figure so that the
    concurrent-client cap and per-client churn both actually bind. Aggregating
    them lets a retainer venture sign unlimited clients, which quietly turns
    every recurring line in the catalog into a money printer.
    """

    mrr: float
    hours_per_week: float


class _VentureSim:
    """One venture's state inside one Monte Carlo path."""

    def __init__(self, v: Venture, cap: float, rng: Rng, haircut: float) -> None:
        self.v = v
        self.rng = rng
        self.cap = cap

        spread = v.spread_multiplier
        k = v.prior_strength

        # -- parameter draws, fixed for this path ------------------------
        self.true_close = rng.beta_mean_k(v.close_rate_mean, k) * cap * haircut
        self.true_close = min(max(self.true_close, 0.0), 1.0)

        # Lead rate: Gamma with the prior mean and a CV set by evidence.
        cv = 0.55 * spread
        shape = 1.0 / (cv * cv)
        self.true_lead_rate = rng.gamma(shape, v.leads_per_sales_hour / shape) * cap * haircut

        vm, vs = lognormal_params(v.deal_value_p10, v.deal_value_p90)
        self.value_mu, self.value_sigma = vm, vs * spread

        dm, ds = lognormal_params(v.delivery_hours_p10, v.delivery_hours_p90)
        # Low capability means the work takes longer, not just that less arrives.
        self.hours_mu = dm - math.log(0.5 + 0.5 * cap)
        self.hours_sigma = ds * spread

        self.true_churn = (
            rng.beta_mean_k(v.monthly_churn_mean, k) if v.is_recurring else 0.0
        )

        # -- running state -----------------------------------------------
        self.setup_hours_left = v.setup_hours
        self.setup_paid = False
        self.pipeline: list[_Lead] = []
        self.active: list[_Deal] = []
        self.won_backlog: list[_Deal] = []
        self.cash_pending: list[_Deal] = []
        self.clients: list[_Client] = []
        self.revenue = 0.0
        self.costs = 0.0
        self.hours_spent = 0.0
        self.first_cash_week: int | None = None
        self.deals_won = 0
        self.wasted_hours = 0.0
        self.neglect_weeks = 0
        self.lost_at_capacity = 0
        self._week = 0

    @property
    def mrr(self) -> float:
        return sum(c.mrr for c in self.clients)

    @property
    def recurring_hours_per_week(self) -> float:
        return sum(c.hours_per_week for c in self.clients)

    # -- one week --------------------------------------------------------

    def step(self, week: int, hours: float) -> float:
        """Advance one week. Returns net cash movement for the week."""
        v = self.v
        cash = 0.0
        self._week = week

        # Fixed costs run whether or not you worked this week.
        weekly_fixed = v.fixed_monthly_cost / WEEKS_PER_MONTH
        if hours > 0 or self.active or self.mrr > 0:
            cash -= weekly_fixed
            self.costs += weekly_fixed

        if hours > 0 and not self.setup_paid:
            cash -= v.setup_capital
            self.costs += v.setup_capital
            self.setup_paid = True

        self.hours_spent += hours
        budget = hours

        # 1. Setup comes first — nothing sells until it exists.
        if self.setup_hours_left > 0:
            used = min(budget, self.setup_hours_left)
            self.setup_hours_left -= used
            budget -= used

        # 2. Delivery before sales, always. Commitments already made outrank
        #    new ones; inverting this is how a services business destroys the
        #    referral rate that was its cheapest lead source.
        budget = self._deliver(budget)

        # 3. Whatever survives goes to the top of the funnel — but only if the
        #    venture is staffed above its minimum. A sales motion run at half
        #    strength does not produce half a pipeline, it produces none: the
        #    follow-ups slip, the cadence breaks, and the hours vanish. This is
        #    why the allocator concentrates rather than spreading, and thin
        #    spreading is the most common way a plan fails without anyone
        #    noticing until month four.
        if budget > 0 and self.setup_hours_left <= 0:
            if hours >= v.min_hours_per_week:
                self._prospect(budget)
            else:
                self.wasted_hours += budget

        # 4. Pipeline ages toward a decision.
        self._advance_pipeline()

        # 5. Recurring revenue and churn.
        cash += self._recurring()

        # 6. Completed work converts to money after the payment lag.
        cash += self._collect(week)

        return cash

    def _deliver(self, budget: float) -> float:
        """Spend hours on committed work. Returns the hours left over."""
        # Retainers bill monthly and must be serviced every week they are held.
        if self.recurring_hours_per_week > 0:
            owed = self.recurring_hours_per_week
            paid = min(budget, owed)
            budget -= paid
            if paid < owed * 0.8:
                # Under-serviced clients leave. Neglect raises churn for the
                # rest of the horizon rather than costing a one-off penalty,
                # because that is how reputational damage actually behaves.
                self.neglect_weeks += 1
                self.true_churn = min(0.95, self.true_churn * 1.35 + 0.01)

        # Pull queued wins into active work as capacity frees up.
        while self.won_backlog and len(self.active) < self.v.max_active_deals:
            self.active.append(self.won_backlog.pop(0))

        for deal in list(self.active):
            if budget <= 0:
                break
            used = min(budget, deal.remaining_hours)
            deal.remaining_hours -= used
            budget -= used
            if deal.remaining_hours <= 1e-9:
                self.active.remove(deal)
                self.cash_pending.append(deal)
        return budget

    def _prospect(self, sales_hours: float) -> None:
        lam = self.true_lead_rate * sales_hours
        for _ in range(self.rng.poisson(lam)):
            self.pipeline.append(_Lead(weeks_to_decision=max(self.v.sales_cycle_weeks, 0.25)))

    def _advance_pipeline(self) -> None:
        still_open: list[_Lead] = []
        for lead in self.pipeline:
            lead.weeks_to_decision -= 1.0
            if lead.weeks_to_decision > 0:
                still_open.append(lead)
                continue
            if self.rng.uniform() < self.true_close:
                self._win()
        self.pipeline = still_open

    def _win(self) -> None:
        value = math.exp(self.rng.normal(self.value_mu, self.value_sigma))
        if self.v.is_recurring:
            # A retainer is an MRR commitment, not a lump sum: it books revenue
            # every month and consumes hours every week until it churns. The
            # cap is real — a fractional engineering seat you cannot staff is a
            # deal you decline, not a deal you take and then fail.
            if len(self.clients) >= self.v.max_active_deals:
                self.lost_at_capacity += 1
                return
            monthly_hours = math.exp(self.rng.normal(self.hours_mu, self.hours_sigma))
            self.clients.append(
                _Client(mrr=value, hours_per_week=monthly_hours / WEEKS_PER_MONTH)
            )
            self.deals_won += 1
            return
        self.deals_won += 1
        deal = _Deal(
            remaining_hours=math.exp(self.rng.normal(self.hours_mu, self.hours_sigma)),
            value=value,
            weeks_to_cash=max(self.v.sales_cycle_weeks * 0.5, 1.0),
        )
        if len(self.active) < self.v.max_active_deals:
            self.active.append(deal)
        elif len(self.won_backlog) < self.v.max_active_deals * 3:
            self.won_backlog.append(deal)
        # Beyond that the buyer will not wait, and the deal is lost.

    def _recurring(self) -> float:
        if not self.clients:
            return 0.0
        weekly = self.mrr / WEEKS_PER_MONTH
        var_cost = weekly * self.v.variable_cost_ratio
        self.revenue += weekly
        self.costs += var_cost
        if self.first_cash_week is None:
            self.first_cash_week = self._week

        # Churn is applied per client, so it is a coin flip each rather than a
        # smooth decay of an aggregate. With two or three clients that
        # distinction dominates the result: losing your only retainer is a cliff,
        # not a 7% dip.
        weekly_churn = 1.0 - (1.0 - self.true_churn) ** (1.0 / WEEKS_PER_MONTH)
        self.clients = [c for c in self.clients if self.rng.uniform() >= weekly_churn]
        return weekly - var_cost

    def _collect(self, week: int) -> float:
        cash = 0.0
        still: list[_Deal] = []
        for deal in self.cash_pending:
            deal.weeks_to_cash -= 1.0
            if deal.weeks_to_cash > 0:
                still.append(deal)
                continue
            var_cost = deal.value * self.v.variable_cost_ratio
            self.revenue += deal.value
            self.costs += var_cost
            cash += deal.value - var_cost
            if self.first_cash_week is None:
                self.first_cash_week = week
        self.cash_pending = still
        return cash

    @property
    def profit(self) -> float:
        return self.revenue - self.costs


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class PathResult:
    net_profit: float
    revenue: float
    min_cash: float
    end_cash: float
    ruined: bool
    weeks_below_reserve: int
    per_venture_profit: dict[str, float]
    per_venture_hours: dict[str, float]
    first_cash_week: int | None
    ending_mrr: float
    wasted_hours: float


@dataclass
class ForecastResult:
    config: SimConfig
    allocation: Allocation
    paths: list[PathResult]

    # -- headline --------------------------------------------------------

    @property
    def p_goal(self) -> float:
        """The only number that matters: P(net profit >= goal)."""
        return fraction_at_least([p.net_profit for p in self.paths], self.config.goal)

    @property
    def expected_profit(self) -> float:
        return mean([p.net_profit for p in self.paths])

    @property
    def median_profit(self) -> float:
        return percentile([p.net_profit for p in self.paths], 50)

    def profit_quantile(self, q: float) -> float:
        return percentile([p.net_profit for p in self.paths], q)

    # -- downside --------------------------------------------------------

    @property
    def p_ruin(self) -> float:
        """Fraction of futures where cash goes negative at some point.

        Ranks above expected profit in every decision this engine makes. A path
        that ruins in month four does not get to collect month six, and no
        amount of upside in the surviving paths compensates for the ones that
        ended.
        """
        return sum(1 for p in self.paths if p.ruined) / max(len(self.paths), 1)

    @property
    def p_below_reserve(self) -> float:
        return sum(1 for p in self.paths if p.weeks_below_reserve > 0) / max(len(self.paths), 1)

    @property
    def worst_case(self) -> float:
        return percentile([p.net_profit for p in self.paths], 5)

    @property
    def p_loss(self) -> float:
        return 1.0 - fraction_at_least([p.net_profit for p in self.paths], 0.0)

    # -- diagnostics -----------------------------------------------------

    @property
    def median_first_cash_week(self) -> float | None:
        weeks = [p.first_cash_week for p in self.paths if p.first_cash_week is not None]
        if not weeks:
            return None
        return percentile(weeks, 50)

    @property
    def p_no_revenue(self) -> float:
        return sum(1 for p in self.paths if p.revenue <= 0) / max(len(self.paths), 1)

    @property
    def expected_ending_mrr(self) -> float:
        return mean([p.ending_mrr for p in self.paths])

    @property
    def wasted_hours(self) -> float:
        return mean([p.wasted_hours for p in self.paths])

    def venture_profit(self, vid: str) -> float:
        return mean([p.per_venture_profit.get(vid, 0.0) for p in self.paths])

    def venture_hourly(self, vid: str) -> float:
        """Expected profit per hour actually spent on this venture."""
        profit = mean([p.per_venture_profit.get(vid, 0.0) for p in self.paths])
        hours = mean([p.per_venture_hours.get(vid, 0.0) for p in self.paths])
        return profit / hours if hours > 0 else 0.0

    def summary(self) -> dict:
        return {
            "p_goal": round(self.p_goal, 4),
            "expected_profit": round(self.expected_profit, 2),
            "median_profit": round(self.median_profit, 2),
            "p10": round(self.profit_quantile(10), 2),
            "p90": round(self.profit_quantile(90), 2),
            "p_loss": round(self.p_loss, 4),
            "p_ruin": round(self.p_ruin, 4),
            "p_below_reserve": round(self.p_below_reserve, 4),
            "median_first_cash_week": self.median_first_cash_week,
            "expected_ending_mrr": round(self.expected_ending_mrr, 2),
            "wasted_hours": round(self.wasted_hours, 1),
        }


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------


def simulate(
    catalog: VentureCatalog,
    allocation: Allocation,
    resources: Resources,
    profile: SkillProfile,
    config: SimConfig | None = None,
) -> ForecastResult:
    cfg = config or SimConfig()
    active_ids = [vid for vid in allocation.active() if catalog.get(vid) is not None]
    caps = {vid: capability(catalog[vid].required_skills, profile) for vid in active_ids}

    results: list[PathResult] = []
    for path_i in range(cfg.paths):
        results.append(
            _run_path(catalog, allocation, resources, caps, cfg, active_ids, path_i)
        )
    return ForecastResult(cfg, allocation, results)


def _run_path(
    catalog: VentureCatalog,
    allocation: Allocation,
    resources: Resources,
    caps: dict[str, float],
    cfg: SimConfig,
    active_ids: list[str],
    path_i: int,
) -> PathResult:
    base = Rng(cfg.seed + path_i * 7919)
    sims = {
        vid: _VentureSim(catalog[vid], caps[vid], base.spawn(vid), cfg.optimism_haircut)
        for vid in active_ids
    }

    cash = resources.starting_capital
    min_cash = cash
    weeks_below = 0
    ruined = False
    first_cash: int | None = None

    for week in range(1, cfg.horizon_weeks + 1):
        cash -= resources.weekly_burn
        for vid, sim in sims.items():
            delta = sim.step(week, allocation.hours.get(vid, 0.0))
            cash += delta
            if delta > 0 and first_cash is None:
                first_cash = week
        min_cash = min(min_cash, cash)
        if cash < resources.min_cash_reserve:
            weeks_below += 1
        if cash < 0:
            ruined = True

    gross_profit = sum(s.profit for s in sims.values())
    # Net of personal burn: the goal is money you keep, not money that passed
    # through. If burn is zero this is identical to gross.
    net = gross_profit - resources.monthly_personal_burn * (cfg.horizon_weeks / WEEKS_PER_MONTH)

    return PathResult(
        net_profit=net,
        revenue=sum(s.revenue for s in sims.values()),
        min_cash=min_cash,
        end_cash=cash,
        ruined=ruined,
        weeks_below_reserve=weeks_below,
        per_venture_profit={vid: s.profit for vid, s in sims.items()},
        per_venture_hours={vid: s.hours_spent for vid, s in sims.items()},
        first_cash_week=first_cash,
        ending_mrr=sum(s.mrr for s in sims.values()),
        wasted_hours=sum(s.wasted_hours for s in sims.values()),
    )
