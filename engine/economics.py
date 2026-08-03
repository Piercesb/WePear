"""The equations.

This is the part of the engine that does not guess. Given inputs, these
functions return the arithmetic that follows from them — no sampling, no
learning, no opinion. Everything uncertain lives upstream in the priors and
downstream in the simulator; this module is deterministic and testable.

Units, fixed everywhere in this file:
    money      USD
    time       months (``t=0`` is the day you start)
    rates      per month unless the name says otherwise
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MONTHS_PER_HALF_YEAR = 6.0
WEEKS_PER_MONTH = 52.0 / 12.0


# ---------------------------------------------------------------------------
# Ramp curves
# ---------------------------------------------------------------------------


def softplus(x: float) -> float:
    """log(1 + e^x), computed without overflowing for large x."""
    if x > 0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def logistic_rate(t: float, ceiling: float, k: float, t_mid: float) -> float:
    """Monthly revenue *rate* at time ``t`` on a logistic ramp.

    Revenue does not switch on. It ramps, because pipelines fill, referrals
    compound, and the first customer is far harder than the tenth. ``t_mid`` is
    when you hit half of your eventual ceiling; ``k`` is how sharply you get
    there.
    """
    z = -k * (t - t_mid)
    if z > 60:  # exp overflows past here and the answer is zero anyway
        return 0.0
    return ceiling / (1.0 + math.exp(z))


def cumulative_factor(k: float, t_mid: float, horizon: float) -> float:
    """Integral of the *unit* logistic ramp over [0, horizon], in months.

    Closed form, so the run-rate solver below is exact rather than iterative:

        ∫₀ᴴ 1/(1 + e^{-k(t - m)}) dt  =  [softplus(k(H - m)) - softplus(-km)] / k

    Multiply by a ceiling to get cumulative dollars. The result is the number of
    "months at full ceiling" the ramp is worth — always less than ``horizon``,
    and that shortfall is exactly the tax the ramp charges you.
    """
    if k <= 0:
        raise ValueError("ramp steepness k must be positive")
    if horizon <= 0:
        return 0.0
    return (softplus(k * (horizon - t_mid)) - softplus(-k * t_mid)) / k


def cumulative_revenue(ceiling: float, k: float, t_mid: float, horizon: float) -> float:
    """Total revenue collected over [0, horizon] under a logistic ramp."""
    return ceiling * cumulative_factor(k, t_mid, horizon)


def required_ceiling(
    goal: float,
    horizon: float = MONTHS_PER_HALF_YEAR,
    k: float = 1.1,
    t_mid: float = 2.5,
    gross_margin: float = 1.0,
) -> float:
    """Peak monthly revenue needed to bank ``goal`` in *profit* by ``horizon``.

    The number this returns is the one people get wrong by 2-3x when they plan
    in their head. "$100k in 6 months" does not mean "$16.7k/month". Under a
    realistic ramp with a mid-point at month 2.5 you only collect about 3.9
    ceiling-months of the 6, and margin eats the rest — so the real target run
    rate is materially higher than the naive division suggests.
    """
    if gross_margin <= 0:
        raise ValueError("gross_margin must be positive")
    factor = cumulative_factor(k, t_mid, horizon)
    if factor <= 0:
        raise ValueError("degenerate ramp: no revenue collected in horizon")
    return goal / (factor * gross_margin)


def naive_run_rate(goal: float, horizon: float = MONTHS_PER_HALF_YEAR) -> float:
    """``goal / horizon`` — the number to compare ``required_ceiling`` against."""
    return goal / horizon


def ramp_tax(
    goal: float,
    horizon: float = MONTHS_PER_HALF_YEAR,
    k: float = 1.1,
    t_mid: float = 2.5,
    gross_margin: float = 1.0,
) -> float:
    """How many times larger the real target is than the naive one."""
    return required_ceiling(goal, horizon, k, t_mid, gross_margin) / naive_run_rate(goal, horizon)


def months_to_cumulative(
    target: float,
    ceiling: float,
    k: float,
    t_mid: float,
    max_months: float = 120.0,
) -> float | None:
    """When cumulative revenue first reaches ``target``. ``None`` if never.

    Bisection on a monotone function, so it converges every time.
    """
    if ceiling <= 0 or target <= 0:
        return None
    if cumulative_revenue(ceiling, k, t_mid, max_months) < target:
        return None
    lo, hi = 0.0, max_months
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if cumulative_revenue(ceiling, k, t_mid, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# Unit economics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitEconomics:
    """The per-customer arithmetic, and the three ratios that decide viability."""

    arpu: float                 # average revenue per user, per month
    variable_cost: float        # cost of serving one user, per month
    acquisition_cost: float     # fully loaded CAC, including your own time
    monthly_churn: float        # fraction of customers lost per month

    @property
    def gross_margin(self) -> float:
        if self.arpu <= 0:
            return 0.0
        return (self.arpu - self.variable_cost) / self.arpu

    @property
    def contribution(self) -> float:
        """Monthly gross profit per retained customer."""
        return self.arpu - self.variable_cost

    @property
    def lifetime_months(self) -> float:
        if self.monthly_churn <= 0:
            return math.inf
        return 1.0 / self.monthly_churn

    @property
    def ltv(self) -> float:
        """Discount-free LTV: contribution / churn.

        Deliberately undiscounted. Over a 6-month horizon a discount rate
        changes the answer by less than the error in your churn estimate, and
        pretending otherwise is false precision.
        """
        if self.monthly_churn <= 0:
            return math.inf
        return self.contribution / self.monthly_churn

    @property
    def ltv_cac(self) -> float:
        if self.acquisition_cost <= 0:
            return math.inf
        return self.ltv / self.acquisition_cost

    @property
    def payback_months(self) -> float:
        """How long a customer takes to repay what you spent to get them."""
        if self.contribution <= 0:
            return math.inf
        return self.acquisition_cost / self.contribution

    def is_viable(self, min_ltv_cac: float = 3.0, max_payback: float = 3.0) -> bool:
        """Viability *for a six-month goal*, which is a stricter test than usual.

        A 12-month payback is a perfectly good business and a useless one here:
        every customer you acquire is cash-negative for the whole horizon. On a
        short clock, payback period matters more than LTV/CAC.
        """
        return (
            self.contribution > 0
            and self.ltv_cac >= min_ltv_cac
            and self.payback_months <= max_payback
        )

    def reasons_against(self, min_ltv_cac: float = 3.0, max_payback: float = 3.0) -> list[str]:
        out: list[str] = []
        if self.contribution <= 0:
            out.append(
                f"negative contribution margin: ${self.arpu:,.0f} revenue vs "
                f"${self.variable_cost:,.0f} cost to serve — every customer loses money"
            )
        if self.ltv_cac < min_ltv_cac:
            out.append(f"LTV/CAC {self.ltv_cac:.2f} below floor of {min_ltv_cac:.1f}")
        if self.payback_months > max_payback:
            out.append(
                f"payback {self.payback_months:.1f} months exceeds the "
                f"{max_payback:.1f}-month limit a 6-month goal allows"
            )
        return out


def breakeven_units(fixed_costs: float, contribution_per_unit: float) -> float:
    """Units per month needed to cover fixed costs."""
    if contribution_per_unit <= 0:
        return math.inf
    return fixed_costs / contribution_per_unit


def effective_hourly(profit: float, hours: float) -> float:
    """Profit per operator-hour — the only cross-venture comparison that works.

    Revenue is not comparable across ventures. A $20k contract that eats 300
    hours is worse than a $6k one that eats 40. Hours are the binding
    constraint, so hours are the denominator.
    """
    if hours <= 0:
        return 0.0
    return profit / hours


# ---------------------------------------------------------------------------
# Position sizing
# ---------------------------------------------------------------------------


def kelly_binary(win_prob: float, net_odds: float) -> float:
    """Kelly fraction for a binary bet paying ``net_odds`` to 1.

        f* = (p·b - q) / b

    Negative means the bet is bad and the optimal size is zero.
    """
    if net_odds <= 0:
        return 0.0
    p = min(max(win_prob, 0.0), 1.0)
    return (p * net_odds - (1.0 - p)) / net_odds


def kelly_continuous(expected_return: float, variance: float) -> float:
    """Kelly fraction for a continuous return: ``mu / sigma^2``."""
    if variance <= 0:
        return 0.0
    return expected_return / variance


def sized_stake(
    bankroll: float,
    kelly_fraction: float,
    kelly_multiplier: float = 0.4,
    max_fraction: float = 0.25,
) -> float:
    """Capital to commit, after the two haircuts that keep you solvent.

    Full Kelly is optimal only if your probabilities are exactly right. Yours
    are not — they came from priors you invented. Fractional Kelly (0.4 here)
    surrenders a little growth for a large reduction in variance, and the hard
    ``max_fraction`` cap catches the case where the model is not merely
    miscalibrated but wrong.
    """
    if kelly_fraction <= 0 or bankroll <= 0:
        return 0.0
    f = min(kelly_fraction * kelly_multiplier, max_fraction)
    return max(0.0, bankroll * f)


# ---------------------------------------------------------------------------
# Time and capacity
# ---------------------------------------------------------------------------


def weekly_to_monthly(x: float) -> float:
    return x * WEEKS_PER_MONTH


def monthly_to_weekly(x: float) -> float:
    return x / WEEKS_PER_MONTH


def capacity_ceiling(hours_per_week: float, billable_rate: float, utilisation: float = 0.6) -> float:
    """Monthly revenue ceiling for time-for-money work.

    ``utilisation`` is the fraction of hours that are actually billable. The
    rest go to sales, scoping, invoicing, and the meeting about the meeting.
    0.6 is generous for a solo operator; 0.5 is the honest default.
    """
    return hours_per_week * utilisation * billable_rate * WEEKS_PER_MONTH
