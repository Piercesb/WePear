import pytest

from engine.forecast import (
    Allocation,
    Resources,
    SimConfig,
    simulate,
)
from engine.skills import SkillProfile
from engine.ventures import Venture, VentureCatalog, load_default_catalog


@pytest.fixture
def catalog():
    return load_default_catalog()


@pytest.fixture
def profile():
    return SkillProfile({
        "outbound": 0.6, "discovery": 0.6, "pricing": 0.5, "scoping": 0.6,
        "eval_design": 0.7, "context_engineering": 0.7, "systems_eng": 0.9,
        "data_eng": 0.8, "delivery_mgmt": 0.7, "writing": 0.5,
        "distribution": 0.3, "ops_finance": 0.5, "forecasting": 0.5,
    })


@pytest.fixture
def resources():
    return Resources(hours_per_week=40, starting_capital=15_000,
                     monthly_personal_burn=3_000, min_cash_reserve=2_000)


def fast(**kw):
    return SimConfig(paths=kw.pop("paths", 300), seed=kw.pop("seed", 11), **kw)


def _no_burn() -> Resources:
    """Resources with no personal burn, so a test can isolate venture cash flow."""
    return Resources(hours_per_week=40, starting_capital=15_000,
                     monthly_personal_burn=0.0, min_cash_reserve=0.0)


class TestDeterminism:
    def test_same_seed_same_answer(self, catalog, profile, resources):
        alloc = Allocation({"agent_reliability_audit": 20, "data_pipeline_contract": 20})
        a = simulate(catalog, alloc, resources, profile, fast())
        b = simulate(catalog, alloc, resources, profile, fast())
        assert a.expected_profit == b.expected_profit
        assert a.p_goal == b.p_goal

    def test_different_seed_different_answer(self, catalog, profile, resources):
        alloc = Allocation({"agent_reliability_audit": 20})
        a = simulate(catalog, alloc, resources, profile, fast(seed=1))
        b = simulate(catalog, alloc, resources, profile, fast(seed=2))
        assert a.expected_profit != b.expected_profit


class TestMonotonicity:
    def test_more_hours_earn_more(self, catalog, profile, resources):
        few = simulate(catalog, Allocation({"agent_reliability_audit": 8}),
                       resources, profile, fast(paths=800))
        many = simulate(catalog, Allocation({"agent_reliability_audit": 30}),
                        resources, profile, fast(paths=800))
        assert many.expected_profit > few.expected_profit

    def test_better_skills_earn_more(self, catalog, resources):
        alloc = Allocation({"agent_reliability_audit": 25})
        weak = SkillProfile({"outbound": 0.1, "discovery": 0.1, "eval_design": 0.2,
                             "context_engineering": 0.2, "scoping": 0.1,
                             "delivery_mgmt": 0.2})
        strong = SkillProfile({k: 0.9 for k in weak.levels})
        a = simulate(catalog, alloc, resources, weak, fast(paths=800))
        b = simulate(catalog, alloc, resources, strong, fast(paths=800))
        assert b.expected_profit > a.expected_profit

    def test_haircut_reduces_the_forecast(self, catalog, profile, resources):
        alloc = Allocation({"agent_reliability_audit": 25})
        full = simulate(catalog, alloc, resources, profile,
                        SimConfig(paths=800, seed=5, optimism_haircut=1.0))
        cut = simulate(catalog, alloc, resources, profile,
                       SimConfig(paths=800, seed=5, optimism_haircut=0.6))
        assert cut.expected_profit < full.expected_profit


class TestConstraints:
    def test_understaffing_wastes_hours(self, catalog, profile, resources):
        """Below the minimum, hours produce nothing — they do not produce less."""
        v = catalog["eval_harness_build"]
        thin = simulate(catalog, Allocation({v.id: v.min_hours_per_week - 2}),
                        resources, profile, fast(paths=400))
        assert thin.wasted_hours > 0
        assert thin.p_no_revenue > 0.9

    def test_retainer_client_cap_binds(self, catalog, profile, resources):
        """The cap must hold, or every recurring venture becomes a money printer."""
        v = catalog["fractional_staff_eng"]
        assert v.max_active_deals == 1
        res = simulate(catalog, Allocation({v.id: 39}), resources, profile,
                       fast(paths=600))
        # One client, at most the top of the deal-value range, run for the horizon.
        ceiling = v.deal_value_p90 * 2.5 * (26 / (52 / 12))
        assert res.profit_quantile(99) < ceiling

    def test_setup_capital_is_charged_once(self, profile):
        v = Venture(
            id="s", name="S", category="c", thesis="t", model="service",
            leads_per_sales_hour=0.0, close_rate_mean=0.0, sales_cycle_weeks=2,
            deal_value_p10=1000, deal_value_p90=2000,
            delivery_hours_p10=10, delivery_hours_p90=20,
            variable_cost_ratio=0.0, setup_capital=5_000, fixed_monthly_cost=0.0,
            min_hours_per_week=1.0,
        )
        cat = VentureCatalog([v])
        # Zero burn so the setup charge is the only thing moving.
        res = simulate(cat, Allocation({"s": 10}), _no_burn(), profile, fast(paths=50))
        # No leads are possible, so 26 weeks of work can only ever cost the setup.
        assert res.expected_profit == pytest.approx(-5_000, rel=1e-6)

    def test_idle_venture_costs_nothing(self, catalog, profile):
        res = simulate(catalog, Allocation({"agent_reliability_audit": 0}),
                       _no_burn(), profile, fast(paths=50))
        assert res.expected_profit == pytest.approx(0.0, abs=1e-9)

    def test_empty_allocation_is_a_flat_zero(self, catalog, profile):
        res = simulate(catalog, Allocation({}), _no_burn(), profile, fast(paths=20))
        assert res.expected_profit == pytest.approx(0.0, abs=1e-9)
        assert res.p_goal == 0.0


class TestRisk:
    def test_burn_without_revenue_causes_ruin(self, catalog, profile):
        broke = Resources(hours_per_week=40, starting_capital=500,
                          monthly_personal_burn=6_000, min_cash_reserve=1_000)
        res = simulate(catalog, Allocation({"eval_harness_build": 20}),
                       broke, profile, fast(paths=300))
        assert res.p_ruin > 0.5

    def test_capital_prevents_ruin(self, catalog, profile):
        rich = Resources(hours_per_week=40, starting_capital=200_000,
                         monthly_personal_burn=3_000, min_cash_reserve=1_000)
        res = simulate(catalog, Allocation({"eval_harness_build": 20}),
                       rich, profile, fast(paths=300))
        assert res.p_ruin == 0.0

    def test_personal_burn_is_deducted_from_net(self, catalog, profile):
        alloc = Allocation({"data_pipeline_contract": 25})
        no_burn = Resources(hours_per_week=40, starting_capital=50_000,
                            monthly_personal_burn=0)
        burn = Resources(hours_per_week=40, starting_capital=50_000,
                         monthly_personal_burn=4_000)
        a = simulate(catalog, alloc, no_burn, profile, fast(paths=400))
        b = simulate(catalog, alloc, burn, profile, fast(paths=400))
        assert a.expected_profit - b.expected_profit == pytest.approx(
            4_000 * (26 / (52 / 12)), rel=1e-6
        )


class TestResultSurface:
    def test_quantiles_are_ordered(self, catalog, profile, resources):
        res = simulate(catalog, Allocation({"agent_reliability_audit": 25}),
                       resources, profile, fast(paths=800))
        assert res.profit_quantile(10) <= res.median_profit <= res.profit_quantile(90)
        assert res.worst_case <= res.median_profit

    def test_probabilities_are_in_range(self, catalog, profile, resources):
        res = simulate(catalog, Allocation({"agent_reliability_audit": 25}),
                       resources, profile, fast(paths=400))
        for p in (res.p_goal, res.p_ruin, res.p_loss, res.p_below_reserve,
                  res.p_no_revenue):
            assert 0.0 <= p <= 1.0

    def test_summary_has_the_headline_fields(self, catalog, profile, resources):
        res = simulate(catalog, Allocation({"agent_reliability_audit": 25}),
                       resources, profile, fast(paths=200))
        s = res.summary()
        for key in ("p_goal", "expected_profit", "median_profit", "p_ruin", "p10", "p90"):
            assert key in s

    def test_per_venture_attribution_sums_to_the_whole(self, catalog, profile, resources):
        alloc = Allocation({"agent_reliability_audit": 14, "data_pipeline_contract": 14})
        res = simulate(catalog, alloc, resources, profile, fast(paths=300))
        parts = sum(res.venture_profit(v) for v in alloc.active())
        burn = 3_000 * (26 / (52 / 12))
        assert parts - burn == pytest.approx(res.expected_profit, rel=1e-6)


class TestAllocationHelpers:
    def test_total_and_active(self):
        a = Allocation({"x": 10, "y": 0, "z": 5})
        assert a.total() == 15
        assert a.active() == ["x", "z"]

    def test_normalise_scales_down_only(self):
        a = Allocation({"x": 30, "y": 30})
        assert a.normalised_to(40).total() == pytest.approx(40)
        assert a.normalised_to(100).total() == pytest.approx(60)
