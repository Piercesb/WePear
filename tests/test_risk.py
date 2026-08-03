import pytest

from engine.allocator import AllocationCandidate
from engine.forecast import Allocation, Resources, SimConfig, simulate
from engine.risk import (
    RiskPolicy,
    Severity,
    build_charter,
    check_unit_economics,
    evaluate_plan,
)
from engine.skills import SkillProfile
from engine.ventures import load_default_catalog


@pytest.fixture
def catalog():
    return load_default_catalog()


@pytest.fixture
def profile():
    return SkillProfile({
        "outbound": 0.6, "discovery": 0.6, "pricing": 0.5, "scoping": 0.6,
        "eval_design": 0.7, "context_engineering": 0.7, "systems_eng": 0.9,
        "data_eng": 0.8, "delivery_mgmt": 0.7,
    })


def candidate(catalog, profile, resources, hours: dict) -> AllocationCandidate:
    alloc = Allocation(hours)
    result = simulate(catalog, alloc, resources, profile, SimConfig(paths=300, seed=8))
    return AllocationCandidate(alloc, result, 0.0)


def codes(violations) -> set[str]:
    return {v.code for v in violations}


class TestPlanEvaluation:
    def test_thin_runway_blocks(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=2_000,
                        monthly_personal_burn=4_000)
        cand = candidate(catalog, profile, res, {"agent_reliability_audit": 20})
        v = evaluate_plan(cand, catalog, res, RiskPolicy(min_runway_months=3))
        assert "RUNWAY" in codes(v)
        assert any(x.severity == Severity.BLOCK for x in v if x.code == "RUNWAY")

    def test_high_ruin_blocks(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=1_000,
                        monthly_personal_burn=7_000)
        cand = candidate(catalog, profile, res, {"eval_harness_build": 20})
        v = evaluate_plan(cand, catalog, res, RiskPolicy(max_ruin=0.05,
                                                         min_runway_months=0.0))
        assert "RUIN" in codes(v)

    def test_healthy_plan_is_committable(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=60_000,
                        monthly_personal_burn=3_000)
        cand = candidate(catalog, profile, res,
                         {"agent_reliability_audit": 20, "data_pipeline_contract": 20})
        v = evaluate_plan(cand, catalog, res, RiskPolicy(max_ruin=0.2, max_p_loss=0.6))
        assert not any(x.severity == Severity.BLOCK for x in v)

    def test_thin_staffing_is_flagged(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=60_000,
                        monthly_personal_burn=1_000)
        # Every venture staffed below its minimum: all hours evaporate.
        cand = candidate(catalog, profile, res,
                         {"eval_harness_build": 3, "context_eng_retainer": 3})
        v = evaluate_plan(cand, catalog, res, RiskPolicy())
        assert "THIN" in codes(v)

    def test_low_goal_probability_is_flagged(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=60_000,
                        monthly_personal_burn=1_000)
        cand = candidate(catalog, profile, res, {"productised_templates": 20})
        v = evaluate_plan(cand, catalog, res, RiskPolicy(min_p_goal_to_commit=0.2))
        assert "GOAL" in codes(v)

    def test_violations_are_sorted_worst_first(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=1_500,
                        monthly_personal_burn=6_000)
        cand = candidate(catalog, profile, res, {"eval_harness_build": 20})
        v = evaluate_plan(cand, catalog, res, RiskPolicy())
        assert [x.severity for x in v] == sorted([x.severity for x in v], reverse=True)

    def test_every_violation_carries_an_action(self, catalog, profile):
        res = Resources(hours_per_week=40, starting_capital=1_500,
                        monthly_personal_burn=6_000)
        cand = candidate(catalog, profile, res, {"eval_harness_build": 20})
        for x in evaluate_plan(cand, catalog, res, RiskPolicy()):
            assert x.action.strip()
            assert str(x).startswith("[")


class TestCharters:
    def test_criteria_are_dated_and_ordered(self, catalog):
        c = build_charter(catalog["agent_reliability_audit"], hours_per_week=20)
        assert c.criteria
        weeks = [k.week for k in c.criteria]
        assert weeks == sorted(weeks)
        assert all(k.week > 0 for k in c.criteria)

    def test_slower_sales_cycles_get_later_first_checkpoints(self, catalog):
        fast = build_charter(catalog["agent_reliability_audit"], 20)   # 2.5-week cycle
        slow = build_charter(catalog["eval_harness_build"], 20)        # 4.5-week cycle
        assert slow.criteria[0].week >= fast.criteria[0].week

    def test_covers_the_whole_funnel(self, catalog):
        c = build_charter(catalog["eval_harness_build"], 20)
        metrics = {k.metric for k in c.criteria}
        assert {"conversations", "proposals", "deals_won", "cash_collected"} <= metrics

    def test_due_at_selects_by_week(self, catalog):
        c = build_charter(catalog["agent_reliability_audit"], 20)
        week = c.criteria[0].week
        assert all(k.week == week for k in c.due_at(week))
        assert c.due_at(9999) == []

    def test_start_week_offsets_every_checkpoint(self, catalog):
        a = build_charter(catalog["agent_reliability_audit"], 20, start_week=1)
        b = build_charter(catalog["agent_reliability_audit"], 20, start_week=11)
        assert min(k.week for k in b.criteria) == min(k.week for k in a.criteria) + 10


class TestUnitEconomicsGate:
    def test_reasonable_venture_passes(self, catalog):
        ue, v = check_unit_economics(
            catalog["agent_reliability_audit"],
            sales_hours_per_deal=15, hourly_opportunity_cost=60,
        )
        assert ue.contribution > 0
        assert not any(x.severity == Severity.BLOCK for x in v)

    def test_expensive_time_destroys_the_economics(self, catalog):
        """Price your hours high enough and every service business fails its own test."""
        _, v = check_unit_economics(
            catalog["agent_reliability_audit"],
            sales_hours_per_deal=200, hourly_opportunity_cost=900,
        )
        assert any(x.severity == Severity.BLOCK for x in v)
