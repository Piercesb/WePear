import pytest

from engine.allocator import BeliefState, VenturePosterior
from engine.ledger import Event, Ledger, observed_rates, update_beliefs, week_of
from datetime import date


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "ledger.jsonl")


def test_event_rejects_unknown_type():
    with pytest.raises(ValueError, match="unknown event type"):
        Event(type="wishful_thinking")


def test_append_and_replay_roundtrip(ledger):
    ledger.extend([
        Event(type="hours", venture_id="a", week=1, hours=20),
        Event(type="lead", venture_id="a", week=1),
        Event(type="lead", venture_id="a", week=1),
        Event(type="win", venture_id="a", week=2),
        Event(type="loss", venture_id="a", week=2),
        Event(type="cash_in", venture_id="a", week=3, amount=8_000),
        Event(type="cash_out", venture_id="a", week=3, amount=500),
    ])
    state = ledger.replay()
    a = state.ventures["a"]
    assert a.hours == 20
    assert a.leads == 2
    assert a.wins == 1 and a.losses == 1
    assert a.close_rate == pytest.approx(0.5)
    assert a.leads_per_hour == pytest.approx(0.1)
    assert a.profit == 7_500
    assert a.profit_per_hour == pytest.approx(375)
    assert a.first_cash_week == 3
    assert state.net_profit == 7_500
    assert state.current_week == 3


def test_replay_of_missing_file_is_empty(tmp_path):
    state = Ledger(tmp_path / "nope.jsonl").replay()
    assert state.net_profit == 0
    assert state.ventures == {}


def test_ledger_is_append_only(ledger):
    ledger.append(Event(type="cash_in", venture_id="a", week=1, amount=100))
    ledger.append(Event(type="cash_in", venture_id="a", week=2, amount=200))
    assert len(list(ledger.events())) == 2
    assert ledger.replay().net_profit == 300


def test_metrics_are_none_before_data(ledger):
    ledger.append(Event(type="lead", venture_id="a", week=1))
    a = ledger.replay().ventures["a"]
    assert a.profit_per_hour is None
    assert a.close_rate is None
    assert a.leads_per_hour is None


def test_kill_is_recorded(ledger):
    ledger.append(Event(type="kill", venture_id="a", week=9, note="missed week 8"))
    assert ledger.replay().ventures["a"].killed_week == 9


def test_forecast_events_do_not_touch_cash(ledger):
    ledger.extend([
        Event(type="forecast", venture_id="a", week=1, amount=12_000, ref="deal-1"),
        Event(type="outcome", venture_id="a", week=4, amount=9_000, ref="deal-1"),
    ])
    assert ledger.replay().net_profit == 0


class TestPace:
    def test_behind_pace(self, ledger):
        ledger.extend([
            Event(type="cash_in", venture_id="a", week=13, amount=10_000),
        ])
        pace = ledger.replay().pace(goal=100_000, horizon_weeks=26)
        assert pace["banked"] == 10_000
        assert pace["remaining"] == 90_000
        assert pace["weeks_left"] == 13
        assert pace["required_weekly_from_here"] == pytest.approx(90_000 / 13)
        assert pace["on_track"] is False
        assert pace["pace_ratio"] < 1.0

    def test_ahead_of_pace(self, ledger):
        ledger.append(Event(type="cash_in", venture_id="a", week=13, amount=70_000))
        pace = ledger.replay().pace(goal=100_000, horizon_weeks=26)
        assert pace["on_track"] is True
        assert pace["pace_ratio"] > 1.0

    def test_required_weekly_rises_as_you_fall_behind(self, ledger):
        """The early-warning signal: this number climbing is the alarm."""
        ledger.append(Event(type="cash_in", venture_id="a", week=5, amount=5_000))
        early = ledger.replay().pace(100_000, 26)["required_weekly_from_here"]
        ledger.append(Event(type="hours", venture_id="a", week=15, hours=1))
        later = ledger.replay().pace(100_000, 26)["required_weekly_from_here"]
        assert later > early

    def test_horizon_end_has_no_required_rate(self, ledger):
        ledger.append(Event(type="cash_in", venture_id="a", week=26, amount=1))
        assert ledger.replay().pace(100_000, 26)["required_weekly_from_here"] is None


def test_update_beliefs_folds_in_actuals(ledger):
    beliefs = BeliefState()
    post = VenturePosterior.from_prior(300, confidence=1)
    post.venture_id = "a"
    beliefs.posteriors["a"] = post
    before = post.expected_hourly

    ledger.extend([
        Event(type="hours", venture_id="a", week=1, hours=100),
        Event(type="cash_in", venture_id="a", week=2, amount=2_000),
    ])
    update_beliefs(beliefs, ledger.replay())
    assert post.n == 1
    assert post.expected_hourly < before  # $20/hour observed against a $300 prior


def test_update_beliefs_skips_ventures_without_hours(ledger):
    beliefs = BeliefState()
    post = VenturePosterior.from_prior(300, confidence=1)
    beliefs.posteriors["a"] = post
    ledger.append(Event(type="lead", venture_id="a", week=1))
    update_beliefs(beliefs, ledger.replay())
    assert post.n == 0


def test_observed_rates_shape(ledger):
    ledger.extend([
        Event(type="hours", venture_id="a", week=1, hours=40),
        Event(type="lead", venture_id="a", week=1),
        Event(type="win", venture_id="a", week=2),
        Event(type="cash_in", venture_id="a", week=3, amount=6_000),
    ])
    rates = observed_rates(ledger.replay())["a"]
    assert rates["hours"] == 40
    assert rates["wins"] == 1
    assert rates["banked"] == 6_000
    assert rates["leads_per_hour"] == pytest.approx(0.025)


def test_week_of():
    start = date(2026, 1, 1)
    assert week_of(start, date(2026, 1, 1)) == 1
    assert week_of(start, date(2026, 1, 7)) == 1
    assert week_of(start, date(2026, 1, 8)) == 2
    assert week_of(start, date(2025, 12, 1)) == 1  # never below week 1
