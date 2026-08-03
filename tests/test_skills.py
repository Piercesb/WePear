import pytest

from engine.skills import (
    SUBSTITUTION_FLOOR,
    Skill,
    SkillProfile,
    SkillRegistry,
    capability,
    learning_schedule,
    rank_skill_gaps,
)
from engine.ventures import default_data_dir


@pytest.fixture
def registry():
    return SkillRegistry.from_json(default_data_dir() / "skills.json")


def test_registry_loads_and_resolves(registry):
    assert len(registry) > 0
    assert registry.get("outbound") is not None
    assert registry.get("nope") is None
    with pytest.raises(KeyError):
        registry.require("nope")


def test_registry_prerequisites_all_exist(registry):
    ids = set(registry.ids())
    for skill in registry:
        for pre in skill.prerequisites:
            assert pre in ids, f"{skill.id} requires unknown skill {pre}"


class TestProfile:
    def test_clamps_and_defaults(self):
        p = SkillProfile({"a": 1.7, "b": -0.5})
        assert p.get("a") == 1.0
        assert p.get("b") == 0.0
        assert p.get("missing") == 0.0

    def test_effective_applies_floor(self):
        p = SkillProfile({"a": 0.0, "b": 1.0})
        assert p.effective("a") == pytest.approx(SUBSTITUTION_FLOOR)
        assert p.effective("b") == pytest.approx(1.0)

    def test_with_level_does_not_mutate(self):
        p = SkillProfile({"a": 0.2})
        q = p.with_level("a", 0.9)
        assert p.get("a") == 0.2
        assert q.get("a") == 0.9

    def test_decay(self, registry):
        p = SkillProfile({"outbound": 1.0})
        skill = registry.require("outbound")
        decayed = p.decayed({"outbound": skill.half_life_months}, registry)
        assert decayed.get("outbound") == pytest.approx(0.5)


class TestCapability:
    required = {"sales": 1.0, "delivery": 1.0}

    def test_bounds(self):
        assert capability(self.required, SkillProfile({"sales": 1.0, "delivery": 1.0})) == \
            pytest.approx(1.0)
        zero = capability(self.required, SkillProfile({}))
        assert 0 < zero <= SUBSTITUTION_FLOOR + 1e-9

    def test_no_requirements_is_neutral(self):
        assert capability({}, SkillProfile({})) == 1.0
        assert capability({"a": 0.0}, SkillProfile({})) == 1.0

    def test_monotone_in_each_skill(self):
        low = capability(self.required, SkillProfile({"sales": 0.2, "delivery": 0.8}))
        high = capability(self.required, SkillProfile({"sales": 0.6, "delivery": 0.8}))
        assert high > low

    def test_punishes_the_weakest_link(self):
        """The core modelling claim: skills are complements, not substitutes.

        A lopsided operator must score below a balanced one with the same total.
        """
        balanced = capability(self.required, SkillProfile({"sales": 0.5, "delivery": 0.5}))
        lopsided = capability(self.required, SkillProfile({"sales": 0.0, "delivery": 1.0}))
        assert lopsided < balanced

    def test_weights_matter(self):
        req = {"sales": 3.0, "delivery": 1.0}
        strong_sales = capability(req, SkillProfile({"sales": 0.9, "delivery": 0.1}))
        strong_delivery = capability(req, SkillProfile({"sales": 0.1, "delivery": 0.9}))
        assert strong_sales > strong_delivery


class TestLearningCurve:
    def test_is_convex(self):
        """The last 20% must cost more than the first 20%, or the ranking lies."""
        s = Skill(id="x", name="X", category="c", hours_to_competence=100)
        first = s.hours_for_delta(0.0, 0.2)
        last = s.hours_for_delta(0.8, 1.0)
        assert last > first

    def test_full_range_equals_stated_hours(self):
        s = Skill(id="x", name="X", category="c", hours_to_competence=100)
        assert s.hours_for_delta(0.0, 1.0) == pytest.approx(100)

    def test_no_hours_for_no_gain(self):
        s = Skill(id="x", name="X", category="c", hours_to_competence=100)
        assert s.hours_for_delta(0.5, 0.5) == 0.0
        assert s.hours_for_delta(0.8, 0.3) == 0.0


class TestGapRanking:
    @pytest.fixture
    def reg(self):
        return SkillRegistry([
            Skill(id="cheap", name="Cheap", category="c", hours_to_competence=10),
            Skill(id="dear", name="Dear", category="c", hours_to_competence=1000),
        ])

    def test_ranks_by_value_per_hour(self, reg):
        profile = SkillProfile({"cheap": 0.0, "dear": 0.0})
        # Both skills buy the same value; only the cost differs.
        gaps = rank_skill_gaps(
            profile, reg, lambda p: 1000 * (p.get("cheap") + p.get("dear"))
        )
        assert [g.skill_id for g in gaps] == ["cheap", "dear"]
        assert gaps[0].value_per_hour > gaps[1].value_per_hour

    def test_skips_maxed_skills(self, reg):
        gaps = rank_skill_gaps(
            SkillProfile({"cheap": 1.0, "dear": 1.0}), reg, lambda p: 0.0
        )
        assert gaps == []

    def test_schedule_respects_budget(self, reg):
        profile = SkillProfile({"cheap": 0.0, "dear": 0.0})
        gaps = rank_skill_gaps(
            profile, reg, lambda p: 1000 * (p.get("cheap") + p.get("dear"))
        )
        chosen = learning_schedule(gaps, hours_available=20)
        assert [g.skill_id for g in chosen] == ["cheap"]
        assert sum(g.hours for g in chosen) <= 20

    def test_schedule_stops_at_value_floor(self, reg):
        profile = SkillProfile({"cheap": 0.0, "dear": 0.0})
        gaps = rank_skill_gaps(profile, reg, lambda p: 0.0)
        assert learning_schedule(gaps, 10_000, min_value_per_hour=1.0) == []
