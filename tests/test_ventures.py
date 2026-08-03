import pytest

from engine.ventures import (
    EVIDENCE_SPREAD,
    EVIDENCE_STRENGTH,
    Venture,
    VentureCatalog,
    load_default_catalog,
)


def make(**overrides) -> Venture:
    base = dict(
        id="v", name="V", category="c", thesis="t", model="service",
        leads_per_sales_hour=0.4, close_rate_mean=0.2, sales_cycle_weeks=3,
        deal_value_p10=5_000, deal_value_p90=20_000,
        delivery_hours_p10=40, delivery_hours_p90=120,
        variable_cost_ratio=0.1,
    )
    base.update(overrides)
    return Venture(**base)


class TestValidation:
    def test_rejects_unknown_model(self):
        with pytest.raises(ValueError, match="model must be"):
            make(model="vibes")

    def test_rejects_unknown_evidence(self):
        with pytest.raises(ValueError, match="unknown evidence"):
            make(evidence="a hunch")

    def test_rejects_inverted_deal_values(self):
        with pytest.raises(ValueError, match="deal value"):
            make(deal_value_p10=20_000, deal_value_p90=5_000)

    def test_rejects_nonpositive_deal_values(self):
        with pytest.raises(ValueError, match="deal value"):
            make(deal_value_p10=0)

    def test_rejects_inverted_delivery_hours(self):
        with pytest.raises(ValueError, match="delivery hours"):
            make(delivery_hours_p10=120, delivery_hours_p90=40)

    def test_rejects_impossible_variable_cost(self):
        with pytest.raises(ValueError, match="variable_cost_ratio"):
            make(variable_cost_ratio=1.0)

    def test_rejects_impossible_close_rate(self):
        with pytest.raises(ValueError, match="close_rate_mean"):
            make(close_rate_mean=1.4)

    def test_recurring_requires_churn(self):
        with pytest.raises(ValueError, match="churn"):
            make(model="retainer", monthly_churn_mean=0.0)

    def test_recurring_accepts_valid_churn(self):
        assert make(model="retainer", monthly_churn_mean=0.07).is_recurring


class TestDerivedQuantities:
    def test_evidence_drives_prior_strength_and_spread(self):
        guess = make(evidence="guess")
        measured = make(evidence="measured")
        assert guess.prior_strength < measured.prior_strength
        assert guess.spread_multiplier > measured.spread_multiplier

    def test_evidence_tables_agree(self):
        assert set(EVIDENCE_STRENGTH) == set(EVIDENCE_SPREAD)

    def test_expected_values_sit_inside_the_interval(self):
        v = make()
        assert v.deal_value_p10 < v.expected_deal_value < v.deal_value_p90 * 1.5
        assert v.delivery_hours_p10 < v.expected_delivery_hours

    def test_naive_hourly_is_gross_of_sales_time(self):
        v = make(deal_value_p10=10_000, deal_value_p90=10_000,
                 delivery_hours_p10=100, delivery_hours_p90=100,
                 variable_cost_ratio=0.0)
        assert v.naive_hourly() == pytest.approx(100, rel=1e-6)

    def test_sales_hours_per_deal_falls_as_capability_rises(self):
        v = make()
        assert v.expected_sales_hours_per_deal(1.0) < v.expected_sales_hours_per_deal(0.4)

    def test_sales_hours_infinite_when_nothing_converts(self):
        assert make(close_rate_mean=0.0).expected_sales_hours_per_deal() == float("inf")

    def test_unit_economics_prices_your_own_time(self):
        v = make()
        free = v.unit_economics(sales_hours_per_deal=20, hourly_opportunity_cost=0)
        costly = v.unit_economics(sales_hours_per_deal=20, hourly_opportunity_cost=150)
        assert costly.acquisition_cost > free.acquisition_cost
        assert costly.contribution < free.contribution

    def test_service_unit_economics_use_a_one_month_life(self):
        ue = make().unit_economics(20, 100)
        assert ue.monthly_churn == 1.0
        assert ue.lifetime_months == pytest.approx(1.0)


class TestCatalog:
    def test_rejects_duplicate_ids(self):
        with pytest.raises(ValueError, match="duplicate"):
            VentureCatalog([make(id="x"), make(id="x")])

    def test_lookup_helpers(self):
        cat = VentureCatalog([make(id="a"), make(id="b")])
        assert len(cat) == 2
        assert cat["a"].id == "a"
        assert cat.get("nope") is None
        assert set(cat.ids()) == {"a", "b"}
        assert len(cat.all()) == 2

    def test_filter(self):
        cat = VentureCatalog([
            make(id="a", model="service"),
            make(id="b", model="retainer", monthly_churn_mean=0.05),
        ])
        assert cat.filter(model="service").ids() == ["a"]


@pytest.fixture(scope="module")
def catalog():
    return load_default_catalog()


class TestDefaultCatalog:
    def test_loads(self, catalog):
        assert len(catalog) >= 5

    def test_all_ventures_validate(self, catalog):
        for v in catalog:
            assert v.thesis.strip(), f"{v.id} has no thesis"
            assert v.required_skills, f"{v.id} requires no skills"
            assert 0.0 <= v.zero_percent_score <= 1.0

    def test_skill_references_resolve(self, catalog):
        from engine.planner import load_registry

        known = set(load_registry().ids())
        for v in catalog:
            for sid in v.required_skills:
                assert sid in known, f"{v.id} references unknown skill {sid}"

    def test_catalog_is_a_barbell(self, catalog):
        """Ballast and exploration must both be present, or the design is broken."""
        scores = [v.zero_percent_score for v in catalog]
        assert min(scores) < 0.3, "no commodity ballast in the catalog"
        assert max(scores) > 0.7, "nothing in the zone where models fail"
