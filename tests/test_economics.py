import math

import pytest

from engine.economics import (
    UnitEconomics,
    breakeven_units,
    capacity_ceiling,
    cumulative_factor,
    cumulative_revenue,
    effective_hourly,
    kelly_binary,
    kelly_continuous,
    logistic_rate,
    months_to_cumulative,
    naive_run_rate,
    ramp_tax,
    required_ceiling,
    sized_stake,
    softplus,
)


def test_softplus_matches_definition_and_survives_large_input():
    for x in (-40, -1, 0, 1, 30):
        assert softplus(x) == pytest.approx(math.log1p(math.exp(x)), rel=1e-12)
    assert softplus(800) == pytest.approx(800.0, rel=1e-9)  # would overflow naively


def test_logistic_rate_shape():
    ceiling, k, t_mid = 10_000, 1.1, 2.5
    assert logistic_rate(t_mid, ceiling, k, t_mid) == pytest.approx(ceiling / 2)
    assert logistic_rate(0, ceiling, k, t_mid) < ceiling / 2
    assert logistic_rate(20, ceiling, k, t_mid) == pytest.approx(ceiling, rel=1e-6)
    assert logistic_rate(-1000, ceiling, k, t_mid) == 0.0


def test_cumulative_factor_matches_numerical_integration():
    """The closed form is the load-bearing bit of the run-rate solver."""
    k, t_mid, horizon = 1.1, 2.5, 6.0
    steps = 200_000
    dt = horizon / steps
    numeric = sum(
        logistic_rate((i + 0.5) * dt, 1.0, k, t_mid) * dt for i in range(steps)
    )
    assert cumulative_factor(k, t_mid, horizon) == pytest.approx(numeric, rel=1e-6)


def test_cumulative_factor_is_less_than_horizon():
    """The ramp always costs you months. If it did not, there is a sign error."""
    assert cumulative_factor(1.1, 2.5, 6.0) < 6.0


def test_cumulative_factor_edges():
    assert cumulative_factor(1.1, 2.5, 0) == 0.0
    with pytest.raises(ValueError):
        cumulative_factor(0, 2.5, 6.0)


def test_required_ceiling_round_trips():
    goal, horizon, k, t_mid = 100_000, 6.0, 1.1, 2.5
    c = required_ceiling(goal, horizon, k, t_mid, gross_margin=1.0)
    assert cumulative_revenue(c, k, t_mid, horizon) == pytest.approx(goal, rel=1e-9)


def test_required_ceiling_exceeds_naive_figure():
    """The headline claim of the run-rate analysis."""
    goal, horizon = 100_000, 6.0
    assert required_ceiling(goal, horizon) > naive_run_rate(goal, horizon)
    assert ramp_tax(goal, horizon) > 1.0


def test_required_ceiling_rises_as_margin_falls():
    high = required_ceiling(100_000, 6.0, gross_margin=0.9)
    low = required_ceiling(100_000, 6.0, gross_margin=0.5)
    assert low > high


def test_required_ceiling_rejects_bad_margin():
    with pytest.raises(ValueError):
        required_ceiling(100_000, 6.0, gross_margin=0.0)


def test_months_to_cumulative():
    k, t_mid, ceiling = 1.1, 2.5, 30_000
    total = cumulative_revenue(ceiling, k, t_mid, 6.0)
    t = months_to_cumulative(total, ceiling, k, t_mid)
    assert t == pytest.approx(6.0, abs=1e-3)


def test_months_to_cumulative_unreachable_returns_none():
    assert months_to_cumulative(10**9, 100, 1.1, 2.5, max_months=6) is None
    assert months_to_cumulative(1000, 0, 1.1, 2.5) is None


class TestUnitEconomics:
    def test_healthy_case(self):
        ue = UnitEconomics(arpu=5000, variable_cost=1500, acquisition_cost=3000,
                           monthly_churn=0.07)
        assert ue.contribution == 3500
        assert ue.gross_margin == pytest.approx(0.7)
        assert ue.lifetime_months == pytest.approx(1 / 0.07)
        assert ue.ltv == pytest.approx(3500 / 0.07)
        assert ue.payback_months == pytest.approx(3000 / 3500)
        assert ue.is_viable()
        assert ue.reasons_against() == []

    def test_negative_contribution_is_flagged(self):
        ue = UnitEconomics(arpu=1000, variable_cost=1400, acquisition_cost=500,
                           monthly_churn=0.1)
        assert ue.contribution < 0
        assert not ue.is_viable()
        assert any("negative contribution" in r for r in ue.reasons_against())
        assert ue.payback_months == math.inf

    def test_slow_payback_fails_on_a_short_clock(self):
        """A fine business that is the wrong business for six months."""
        ue = UnitEconomics(arpu=200, variable_cost=40, acquisition_cost=1400,
                           monthly_churn=0.03)
        assert ue.ltv_cac > 3.0        # healthy by the usual test
        assert ue.payback_months > 3.0  # and useless here
        assert not ue.is_viable()
        assert any("payback" in r for r in ue.reasons_against())

    def test_zero_churn_gives_infinite_ltv(self):
        ue = UnitEconomics(arpu=100, variable_cost=10, acquisition_cost=50,
                           monthly_churn=0.0)
        assert ue.lifetime_months == math.inf
        assert ue.ltv == math.inf

    def test_zero_cac_gives_infinite_ratio(self):
        ue = UnitEconomics(arpu=100, variable_cost=10, acquisition_cost=0,
                           monthly_churn=0.1)
        assert ue.ltv_cac == math.inf


def test_breakeven_units():
    assert breakeven_units(3000, 250) == pytest.approx(12)
    assert breakeven_units(3000, 0) == math.inf
    assert breakeven_units(3000, -5) == math.inf


def test_effective_hourly():
    assert effective_hourly(6000, 40) == 150
    assert effective_hourly(6000, 0) == 0.0


def test_effective_hourly_ranks_by_time_not_headline_value():
    """A bigger contract is not a better one."""
    assert effective_hourly(20_000, 300) < effective_hourly(6_000, 40)


def test_kelly_binary():
    assert kelly_binary(0.6, 1.0) == pytest.approx(0.2)
    assert kelly_binary(0.4, 1.0) < 0  # bad bet
    assert kelly_binary(0.6, 0) == 0.0


def test_kelly_continuous():
    assert kelly_continuous(0.1, 0.04) == pytest.approx(2.5)
    assert kelly_continuous(0.1, 0) == 0.0


def test_sized_stake_applies_both_haircuts():
    # Fractional Kelly: 0.5 * 0.4 = 0.2 of bankroll.
    assert sized_stake(10_000, 0.5, kelly_multiplier=0.4, max_fraction=0.25) == \
        pytest.approx(2000)
    # Hard cap binds when Kelly is aggressive.
    assert sized_stake(10_000, 5.0, kelly_multiplier=0.4, max_fraction=0.25) == \
        pytest.approx(2500)


def test_sized_stake_declines_bad_bets():
    assert sized_stake(10_000, -0.2) == 0.0
    assert sized_stake(0, 0.5) == 0.0


def test_capacity_ceiling_prices_non_billable_time():
    full = capacity_ceiling(40, 150, utilisation=1.0)
    real = capacity_ceiling(40, 150, utilisation=0.6)
    assert real == pytest.approx(full * 0.6)
    assert real == pytest.approx(40 * 0.6 * 150 * (52 / 12))
