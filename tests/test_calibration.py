import pytest

from engine.calibration import (
    MAX_HAIRCUT,
    MIN_HAIRCUT,
    BinaryPrediction,
    MagnitudePrediction,
    derive_haircut,
    from_ledger,
    reliability_buckets,
    score,
)
from engine.ledger import Event, Ledger


class TestBrier:
    def test_perfect_forecaster_scores_zero(self):
        preds = [BinaryPrediction("a", 1.0, True), BinaryPrediction("b", 0.0, False)]
        assert score(preds, []).brier == pytest.approx(0.0)

    def test_always_fifty_percent_matches_the_baseline(self):
        preds = [BinaryPrediction(str(i), 0.5, i % 2 == 0) for i in range(10)]
        r = score(preds, [])
        assert r.brier == pytest.approx(0.25)
        assert r.brier == pytest.approx(r.brier_baseline)

    def test_confidently_wrong_scores_worst(self):
        r = score([BinaryPrediction("a", 1.0, False)], [])
        assert r.brier == pytest.approx(1.0)

    def test_unresolved_predictions_are_excluded(self):
        r = score([BinaryPrediction("a", 0.8, None)], [])
        assert r.n_binary == 0
        assert r.brier is None


class TestMagnitudeBias:
    def test_detects_systematic_optimism(self):
        preds = [MagnitudePrediction(str(i), predicted=10_000, actual=5_000)
                 for i in range(8)]
        r = score([], preds)
        assert r.ratio_bias == pytest.approx(0.5, rel=1e-6)
        assert r.log_bias < 0
        assert r.is_overconfident

    def test_detects_pessimism(self):
        preds = [MagnitudePrediction(str(i), predicted=5_000, actual=10_000)
                 for i in range(8)]
        r = score([], preds)
        assert r.ratio_bias == pytest.approx(2.0, rel=1e-6)
        assert not r.is_overconfident
        assert "pessimistic" in r.summary()["verdict"]

    def test_symmetric_in_log_space(self):
        """Being wrong by 2x and by 0.5x must count the same."""
        over = score([], [MagnitudePrediction("a", 100, 50)]).log_bias
        under = score([], [MagnitudePrediction("a", 50, 100)]).log_bias
        assert over == pytest.approx(-under)

    def test_ignores_nonpositive_values(self):
        r = score([], [MagnitudePrediction("a", 0, 100),
                       MagnitudePrediction("b", 100, 0)])
        assert r.n_magnitude == 0
        assert r.ratio_bias is None


class TestHaircut:
    def test_no_data_means_no_correction(self):
        assert derive_haircut([], None) == 1.0

    def test_stays_within_bounds(self):
        awful = [BinaryPrediction(str(i), 0.95, False) for i in range(80)]
        assert MIN_HAIRCUT <= derive_haircut(awful, 0.01) <= MAX_HAIRCUT

    def test_never_exceeds_one(self):
        """A lucky month must not be allowed to inflate future forecasts."""
        lucky = [BinaryPrediction(str(i), 0.1, True) for i in range(50)]
        assert derive_haircut(lucky, 5.0) <= MAX_HAIRCUT

    def test_optimism_produces_a_discount(self):
        optimistic = [BinaryPrediction(str(i), 0.8, i % 4 == 0) for i in range(40)]
        assert derive_haircut(optimistic, None) < 1.0

    def test_shrinks_toward_one_on_thin_data(self):
        few = [BinaryPrediction("a", 0.9, False)]
        many = [BinaryPrediction(str(i), 0.9, False) for i in range(60)]
        assert derive_haircut(few, None) > derive_haircut(many, None)

    def test_takes_the_more_conservative_signal(self):
        """A good magnitude score must not mask a bad conversion score."""
        bad_conversion = [BinaryPrediction(str(i), 0.9, False) for i in range(40)]
        both = derive_haircut(bad_conversion, 1.5)
        conversion_only = derive_haircut(bad_conversion, None)
        assert both == pytest.approx(conversion_only)


def test_reliability_buckets_expose_miscalibration():
    """The 70-80% bucket resolving at 25% is the pattern to catch."""
    preds = [BinaryPrediction(str(i), 0.75, i % 4 == 0) for i in range(20)]
    buckets = reliability_buckets(preds)
    row = next(b for b in buckets if b["n"] == 20)
    assert row["mean_predicted"] == pytest.approx(0.75)
    assert row["actual_rate"] == pytest.approx(0.25)


def test_reliability_buckets_skip_empty_ranges():
    assert reliability_buckets([]) == []


class TestFromLedger:
    def test_splits_binary_from_magnitude(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.extend([
            Event(type="forecast", week=1, amount=0.7, ref="close-1"),
            Event(type="outcome", week=4, amount=1.0, ref="close-1"),
            Event(type="forecast", week=1, amount=12_000, ref="size-1"),
            Event(type="outcome", week=5, amount=8_000, ref="size-1"),
        ])
        r = from_ledger(ledger)
        assert r.n_binary == 1
        assert r.n_magnitude == 1
        assert r.ratio_bias == pytest.approx(8_000 / 12_000, rel=1e-6)

    def test_unresolved_forecasts_are_ignored(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.append(Event(type="forecast", week=1, amount=0.6, ref="open"))
        r = from_ledger(ledger)
        assert r.n_binary == 0
        assert r.haircut == 1.0

    def test_empty_ledger_is_neutral(self, tmp_path):
        r = from_ledger(Ledger(tmp_path / "none.jsonl"))
        assert r.haircut == 1.0
        assert "not enough" in r.summary()["verdict"]

    def test_optimistic_history_produces_a_haircut(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        for i in range(30):
            ledger.append(Event(type="forecast", week=1, amount=0.8, ref=f"d{i}"))
            ledger.append(Event(type="outcome", week=6, amount=1.0 if i % 5 == 0 else 0.0,
                                ref=f"d{i}"))
        r = from_ledger(ledger)
        assert r.haircut < 1.0
        assert "optimistic" in r.summary()["verdict"]
