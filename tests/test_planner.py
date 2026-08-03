import json

import pytest

from engine.cli import main
from engine.forecast import Resources
from engine.ledger import Event, Ledger
from engine.planner import plan, run_rate_analysis, weekly_review
from engine.risk import RiskPolicy, Severity
from engine.skills import SkillProfile


@pytest.fixture(scope="module")
def profile():
    return SkillProfile({
        "outbound": 0.6, "discovery": 0.6, "pricing": 0.5, "scoping": 0.6,
        "eval_design": 0.7, "context_engineering": 0.7, "systems_eng": 0.9,
        "data_eng": 0.8, "delivery_mgmt": 0.7, "writing": 0.5,
        "distribution": 0.3, "ops_finance": 0.5, "forecasting": 0.5,
    })


@pytest.fixture(scope="module")
def resources():
    return Resources(hours_per_week=40, starting_capital=25_000,
                     monthly_personal_burn=3_000)


@pytest.fixture(scope="module")
def built(profile, resources):
    return plan(profile, resources, goal=100_000, horizon_weeks=26, paths=300,
                max_concurrent=2)


class TestRunRate:
    def test_required_exceeds_naive(self):
        r = run_rate_analysis(100_000, 26)
        assert r["required_peak_monthly"] > r["naive_monthly"]
        assert r["ramp_tax_multiple"] > 1.0

    def test_note_quotes_both_numbers(self):
        r = run_rate_analysis(100_000, 26)
        assert f"{r['required_peak_monthly']:,.0f}" in r["note"]

    def test_scales_with_the_goal(self):
        small = run_rate_analysis(50_000, 26)["required_peak_monthly"]
        big = run_rate_analysis(100_000, 26)["required_peak_monthly"]
        assert big == pytest.approx(small * 2, rel=1e-6)


class TestPlan:
    def test_produces_every_section(self, built):
        assert built.allocation.allocation.active()
        assert built.charters
        assert built.skill_gaps
        assert built.breakdown
        assert built.run_rate["required_peak_monthly"] > 0
        assert 0.0 <= built.p_goal <= 1.0

    def test_allocation_fits_the_budget(self, built, resources):
        assert built.allocation.allocation.total() <= resources.hours_per_week + 1e-6

    def test_one_charter_per_staffed_venture(self, built):
        assert {c.venture_id for c in built.charters} == \
            set(built.allocation.allocation.active())

    def test_skill_gaps_are_ranked(self, built):
        vps = [g.value_per_hour for g in built.skill_gaps]
        assert vps == sorted(vps, reverse=True)

    def test_skill_gaps_are_relevant_to_the_chosen_plan(self, built):
        """Ranking generically useful skills would be noise; these must be the
        skills the chosen ventures actually need."""
        needed = {
            sid
            for vid in built.allocation.allocation.active()
            for sid in built.catalog[vid].required_skills
        }
        assert {g.skill_id for g in built.skill_gaps} <= needed

    def test_learning_plan_respects_its_budget(self, profile, resources):
        p = plan(profile, resources, paths=200, max_concurrent=1, learning_hours=40)
        assert sum(g.hours for g in p.learning_plan) <= 40

    def test_committability_matches_the_violations(self, built):
        blocks = [v for v in built.violations if v.severity == Severity.BLOCK]
        assert built.is_committable == (not blocks)

    def test_hopeless_resources_are_blocked(self, profile):
        broke = Resources(hours_per_week=40, starting_capital=800,
                          monthly_personal_burn=6_000)
        p = plan(profile, broke, paths=200, max_concurrent=1,
                 policy=RiskPolicy(min_runway_months=3))
        assert not p.is_committable

    def test_more_hours_raise_the_odds(self, profile):
        """A sanity check on the whole stack, end to end."""
        few = plan(profile, Resources(hours_per_week=12, starting_capital=25_000,
                                      monthly_personal_burn=2_000),
                   paths=400, max_concurrent=1)
        many = plan(profile, Resources(hours_per_week=45, starting_capital=25_000,
                                       monthly_personal_burn=2_000),
                    paths=400, max_concurrent=1)
        assert many.p_goal >= few.p_goal

    def test_is_reproducible(self, profile, resources):
        a = plan(profile, resources, paths=200, max_concurrent=1, seed=5)
        b = plan(profile, resources, paths=200, max_concurrent=1, seed=5)
        assert a.p_goal == b.p_goal
        assert a.allocation.allocation.hours == b.allocation.allocation.hours


class TestLedgerIntegration:
    def test_calibration_haircut_reaches_the_simulator(self, profile, resources, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        for i in range(30):
            ledger.append(Event(type="forecast", week=1, amount=0.8, ref=f"d{i}"))
            ledger.append(Event(type="outcome", week=6, amount=0.0, ref=f"d{i}"))
        p = plan(profile, resources, paths=200, max_concurrent=1, ledger=ledger)
        assert p.calibration is not None
        assert p.calibration.haircut < 1.0
        assert p.config.optimism_haircut == p.calibration.haircut

    def test_beliefs_absorb_logged_results(self, profile, resources, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.extend([
            Event(type="hours", venture_id="data_pipeline_contract", week=1, hours=200),
            Event(type="cash_in", venture_id="data_pipeline_contract", week=4,
                  amount=1_000),
        ])
        p = plan(profile, resources, paths=200, max_concurrent=1, ledger=ledger)
        post = p.beliefs.get("data_pipeline_contract")
        assert post.n == 1
        assert post.observed_hourly == pytest.approx(5.0)

    def test_weekly_review_reports_pace_and_checkpoints(self, built, tmp_path):
        vid = built.allocation.allocation.active()[0]
        week = built.charters[0].criteria[0].week
        ledger = Ledger(tmp_path / "review.jsonl")
        ledger.extend([
            Event(type="hours", venture_id=vid, week=week, hours=100),
            Event(type="cash_in", venture_id=vid, week=week, amount=12_000),
        ])
        review = weekly_review(built, ledger)
        assert review["week"] == week
        assert review["pace"]["banked"] == 12_000
        assert review["checkpoints_due"]
        assert all("verdict" in c for c in review["checkpoints_due"])

    def test_missed_checkpoint_says_kill_or_fix(self, built, tmp_path):
        vid = built.charters[0].venture_id
        week = built.charters[0].criteria[0].week
        ledger = Ledger(tmp_path / "miss.jsonl")
        ledger.append(Event(type="hours", venture_id=vid, week=week, hours=100))
        review = weekly_review(built, ledger)
        due = [c for c in review["checkpoints_due"] if not c["met"]]
        assert due
        assert "KILL OR FIX" in due[0]["verdict"]


class TestCli:
    def test_runrate(self, capsys):
        assert main(["runrate", "--goal", "50000"]) == 0
        assert "actually required" in capsys.readouterr().out

    def test_ventures(self, capsys):
        assert main(["ventures"]) == 0
        assert "Venture catalog" in capsys.readouterr().out

    def test_plan_writes_json(self, tmp_path, capsys):
        out = tmp_path / "plan.json"
        code = main(["plan", "--paths", "150", "--max-concurrent", "1",
                     "--json", str(out)])
        assert code in (0, 2)  # 2 means "produced, but has BLOCK items"
        data = json.loads(out.read_text())
        assert {"goal", "allocation", "forecast", "charters", "skill_gaps"} <= set(data)
        assert "P(hit" in capsys.readouterr().out

    def test_skills(self, capsys):
        assert main(["skills", "--paths", "150", "--max-concurrent", "1"]) == 0
        assert "Skill gaps" in capsys.readouterr().out

    def test_init_profile_and_refuses_to_clobber(self, tmp_path, capsys):
        out = tmp_path / "p.json"
        assert main(["init-profile", "--out", str(out)]) == 0
        assert "levels" in json.loads(out.read_text())
        assert main(["init-profile", "--out", str(out)]) == 1
        assert main(["init-profile", "--out", str(out), "--force"]) == 0

    def test_log_then_calibrate(self, tmp_path, capsys):
        led = tmp_path / "l.jsonl"
        assert main(["log", "cash_in", "--venture", "a", "--week", "3",
                     "--amount", "5000", "--ledger", str(led)]) == 0
        assert main(["calibrate", "--ledger", str(led)]) == 0
        assert "calibration" in capsys.readouterr().out.lower()

    def test_review(self, tmp_path, capsys):
        led = tmp_path / "l.jsonl"
        main(["log", "cash_in", "--venture", "agent_reliability_audit",
              "--week", "4", "--amount", "9000", "--ledger", str(led)])
        assert main(["review", "--paths", "150", "--max-concurrent", "1",
                     "--ledger", str(led)]) == 0
        out = capsys.readouterr().out
        assert "Week 4 review" in out
        assert "required per week" in out

    def test_log_rejects_unknown_event_type(self):
        with pytest.raises(SystemExit):
            main(["log", "manifesting"])
