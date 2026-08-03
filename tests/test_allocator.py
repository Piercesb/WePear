import math

import pytest

from engine.allocator import (
    BeliefState,
    Objective,
    VenturePosterior,
    build_priors,
    explain_allocation,
    optimise_allocation,
)
from engine.forecast import Allocation, Resources, SimConfig, simulate
from engine.rng import Rng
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
        "data_eng": 0.8, "delivery_mgmt": 0.7, "writing": 0.5,
        "distribution": 0.3, "ops_finance": 0.5, "forecasting": 0.5,
    })


@pytest.fixture
def resources():
    return Resources(hours_per_week=40, starting_capital=20_000,
                     monthly_personal_burn=3_000)


class TestPosterior:
    def test_prior_reflects_the_stated_rate(self):
        p = VenturePosterior.from_prior(expected_hourly=120, confidence=5)
        assert p.expected_hourly == pytest.approx(120, rel=0.2)

    def test_more_confidence_means_tighter_prior(self):
        loose = VenturePosterior.from_prior(120, confidence=0.5)
        tight = VenturePosterior.from_prior(120, confidence=20)
        assert tight.tau2 < loose.tau2

    def test_update_moves_toward_the_observation(self):
        p = VenturePosterior.from_prior(200, confidence=1)
        before = p.expected_hourly
        p.update(profit=1000, hours=100)  # $10/hour: far below the prior
        assert p.expected_hourly < before
        assert p.n == 1

    def test_update_shrinks_uncertainty(self):
        p = VenturePosterior.from_prior(200, confidence=1)
        before = p.tau2
        p.update(profit=5000, hours=50)
        assert p.tau2 < before

    def test_repeated_evidence_converges_on_it(self):
        """Enough data must overwhelm a badly wrong prior."""
        p = VenturePosterior.from_prior(500, confidence=1)
        for _ in range(60):
            p.update(profit=800, hours=10)  # a consistent $80/hour
        assert p.expected_hourly == pytest.approx(80, rel=0.15)

    def test_losses_are_recorded_not_discarded(self):
        p = VenturePosterior.from_prior(200, confidence=1)
        before = p.expected_hourly
        p.update(profit=-4000, hours=80)
        assert p.expected_hourly < before
        assert p.observed_hourly == pytest.approx(-50)

    def test_zero_hours_is_ignored(self):
        p = VenturePosterior.from_prior(200, confidence=1)
        p.update(profit=1000, hours=0)
        assert p.n == 0

    def test_sampling_is_centred_and_variable(self):
        p = VenturePosterior.from_prior(100, confidence=4)
        rng = Rng(3)
        draws = [p.sample(rng) for _ in range(4000)]
        assert len(set(draws)) > 3000
        assert all(d > 0 for d in draws)
        median = sorted(draws)[len(draws) // 2]
        assert median == pytest.approx(math.exp(p.mu), rel=0.1)

    def test_exploration_decays_with_evidence(self):
        """Thompson sampling's whole trick: uncertain arms get tried."""
        rng = Rng(9)
        naive = VenturePosterior.from_prior(100, confidence=1)
        learned = VenturePosterior.from_prior(100, confidence=1)
        for _ in range(50):
            learned.update(profit=1000, hours=10)

        def spread(post):
            xs = [post.sample(rng) for _ in range(2000)]
            return sorted(xs)[1900] - sorted(xs)[100]

        assert spread(learned) < spread(naive)

    def test_credible_interval_brackets_the_mean(self):
        p = VenturePosterior.from_prior(100, confidence=4)
        lo, hi = p.credible_interval(0.8)
        assert lo < math.exp(p.mu) < hi


class TestBeliefState:
    def test_priors_cover_every_venture(self, catalog, resources, profile):
        b = build_priors(catalog, resources, profile, SimConfig(paths=60), paths=60)
        assert set(b.posteriors) == set(catalog.ids())
        assert all(p.expected_hourly > 0 for p in b.posteriors.values())

    def test_evidence_level_sets_prior_confidence(self, catalog, resources, profile):
        b = build_priors(catalog, resources, profile, SimConfig(paths=60), paths=60)
        guess = b.get("context_eng_retainer")     # evidence: guess
        observed = b.get("data_pipeline_contract")  # evidence: observed
        assert observed.tau2 < guess.tau2

    def test_observe_is_a_no_op_for_unknown_ventures(self):
        b = BeliefState()
        b.observe("nope", 100, 10)  # must not raise

    def test_sample_ranking_is_ordered(self, catalog, resources, profile):
        b = build_priors(catalog, resources, profile, SimConfig(paths=60), paths=60)
        ranking = b.sample_ranking(Rng(1))
        values = [v for _, v in ranking]
        assert values == sorted(values, reverse=True)

    def test_table_is_serialisable(self, catalog, resources, profile):
        b = build_priors(catalog, resources, profile, SimConfig(paths=60), paths=60)
        rows = b.table()
        assert rows and {"venture", "expected_hourly", "ci80_low"} <= set(rows[0])


class TestObjective:
    def _result(self, catalog, resources, profile, alloc):
        return simulate(catalog, Allocation(alloc), resources, profile,
                        SimConfig(paths=200, seed=4))

    def test_ruin_is_penalised(self, catalog, resources, profile):
        res = self._result(catalog, resources, profile, {"agent_reliability_audit": 20})
        lenient = Objective(max_ruin=1.0).score(res)
        strict = Objective(max_ruin=0.0, ruin_penalty=100).score(res)
        assert strict <= lenient

    def test_unknown_objective_raises(self, catalog, resources, profile):
        res = self._result(catalog, resources, profile, {"agent_reliability_audit": 20})
        with pytest.raises(ValueError):
            Objective(name="vibes").score(res)

    def test_downside_weight_shifts_the_score(self, catalog, resources, profile):
        res = self._result(catalog, resources, profile, {"agent_reliability_audit": 20})
        plain = Objective(max_ruin=1.0).score(res)
        weighted = Objective(max_ruin=1.0, downside_weight=1.0).score(res)
        assert weighted != plain


@pytest.fixture(scope="module")
def solved():
    """One optimiser run, shared across the assertions about it."""
    catalog = load_default_catalog()
    profile = SkillProfile({
        "outbound": 0.6, "discovery": 0.6, "pricing": 0.5, "scoping": 0.6,
        "eval_design": 0.7, "context_engineering": 0.7, "systems_eng": 0.9,
        "data_eng": 0.8, "delivery_mgmt": 0.7,
    })
    resources = Resources(hours_per_week=40, starting_capital=20_000,
                          monthly_personal_burn=3_000)
    cand = optimise_allocation(
        catalog, resources, profile, SimConfig(paths=300, seed=17),
        Objective(max_ruin=0.2), max_concurrent=2,
        coarse_paths=80, refine_paths=150, final_paths=400, shortlist=2,
    )
    return catalog, profile, resources, cand


class TestOptimiser:
    def test_respects_the_hour_budget(self, solved):
        _, _, resources, cand = solved
        assert cand.allocation.total() <= resources.hours_per_week + 1e-6

    def test_respects_the_concurrency_limit(self, solved):
        _, _, _, cand = solved
        assert len(cand.allocation.active()) <= 2

    def test_every_venture_is_staffed_above_its_minimum(self, solved):
        catalog, _, _, cand = solved
        for vid, hours in cand.allocation.hours.items():
            if hours > 0:
                assert hours >= catalog[vid].min_hours_per_week - 1e-9

    def test_beats_an_arbitrary_allocation(self, solved):
        """A search that cannot beat a naive split is not earning its runtime."""
        catalog, profile, resources, cand = solved
        cfg = SimConfig(paths=400, seed=17 + 991)
        obj = Objective(max_ruin=0.2)
        naive = Allocation({"productised_templates": 20, "vertical_workflow_saas": 20})
        assert obj.score(cand.result) > obj.score(
            simulate(catalog, naive, resources, profile, cfg)
        )

    def test_rejects_impossible_budgets(self, catalog, profile):
        starving = Resources(hours_per_week=0.5, starting_capital=1.0)
        with pytest.raises(ValueError, match="no venture fits"):
            optimise_allocation(catalog, starving, profile, SimConfig(paths=20))

    def test_explain_returns_a_row_per_venture(self, solved):
        catalog, profile, _, cand = solved
        rows = explain_allocation(cand, catalog, profile)
        assert len(rows) == len(cand.allocation.hours)
        assert {"venture", "hours_per_week", "capability", "profit_per_hour"} <= set(rows[0])
        # Sorted by hours, descending.
        hours = [r["hours_per_week"] for r in rows]
        assert hours == sorted(hours, reverse=True)
