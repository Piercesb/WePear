"""Calibration: measuring how wrong you are, and correcting for it automatically.

Every number this engine produces is downstream of priors somebody invented.
That is unavoidable. What is avoidable is *never checking them*.

This module scores your predictions against outcomes and turns the result into
the ``optimism_haircut`` that the simulator applies to lead and close rates. The
haircut is the engine's most valuable single feature, because the dominant error
in any six-month revenue plan is not variance — it is systematic optimism about
how many people say yes and how fast. Variance averages out. Bias does not.

Two scores, for two kinds of prediction:

*   **Brier score** for binary predictions ("will this deal close?"). Lower is
    better; 0.25 is what you get by always saying 50%.
*   **Log ratio bias** for magnitude predictions ("this deal will be $12k").
    Measured in log space because being wrong by 2x and by 0.5x should count the
    same, and in dollar space they do not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .ledger import Ledger

# Bounds on the haircut. Below 0.5 the engine would be so pessimistic it stops
# recommending anything; above 1.0 it would inflate your forecasts on the
# strength of a lucky fortnight, which is exactly the failure this prevents.
MIN_HAIRCUT = 0.5
MAX_HAIRCUT = 1.0


@dataclass
class BinaryPrediction:
    ref: str
    probability: float
    outcome: bool | None = None
    note: str = ""


@dataclass
class MagnitudePrediction:
    ref: str
    predicted: float
    actual: float | None = None
    note: str = ""


@dataclass
class CalibrationReport:
    n_binary: int
    brier: float | None
    brier_baseline: float | None
    n_magnitude: int
    log_bias: float | None
    """Mean of log(actual / predicted). Negative means you overestimate."""
    ratio_bias: float | None
    """exp(log_bias): the factor your *magnitude* predictions are off by. 0.7
    means deals land at 70% of the size you forecast."""
    haircut: float
    binary_ratio: float | None = None
    """Deals actually won divided by deals your probabilities expected to win.
    0.4 means you close two-fifths of what you think you will."""
    buckets: list[dict] = field(default_factory=list)

    @property
    def worst_bias(self) -> float | None:
        """The less flattering of the two bias signals.

        Reported rather than an average, for the same reason the haircut takes
        the minimum: a good deal-size estimate must not be allowed to disguise a
        bad conversion estimate. Missing your close rate is what actually sinks
        a six-month plan.
        """
        signals = [b for b in (self.ratio_bias, self.binary_ratio) if b is not None]
        return min(signals) if signals else None

    @property
    def is_overconfident(self) -> bool:
        worst = self.worst_bias
        return worst is not None and worst < 0.9

    def summary(self) -> dict:
        return {
            "binary_predictions": self.n_binary,
            "brier": round(self.brier, 4) if self.brier is not None else None,
            "brier_baseline_always_50pct": (
                round(self.brier_baseline, 4) if self.brier_baseline is not None else None
            ),
            "binary_ratio": (
                round(self.binary_ratio, 3) if self.binary_ratio is not None else None
            ),
            "magnitude_predictions": self.n_magnitude,
            "ratio_bias": round(self.ratio_bias, 3) if self.ratio_bias is not None else None,
            "optimism_haircut": round(self.haircut, 3),
            "verdict": self._verdict(),
        }

    def _verdict(self) -> str:
        if self.n_binary + self.n_magnitude < 5:
            return (
                "not enough resolved predictions to score yet — log a forecast "
                "every time you send a proposal, and this becomes meaningful "
                "after about ten"
            )
        worst = self.worst_bias
        if worst is None:
            return "no bias signal available"
        where = self._where(worst)
        if worst < 0.7:
            return (
                f"strongly optimistic: {where} land at {worst:.0%} of forecast. "
                "The haircut is now doing heavy lifting — treat the raw priors in "
                "the catalog as wrong and edit them"
            )
        if worst < 0.9:
            return (
                f"mildly optimistic: {where} land at {worst:.0%} of forecast. "
                "Normal, and now corrected for"
            )
        if worst > 1.15:
            return (
                "pessimistic: you are underestimating outcomes. Consider raising "
                "prices before raising volume"
            )
        return "well calibrated — the forecasts can be taken at face value"

    def _where(self, worst: float) -> str:
        if self.binary_ratio is not None and worst == self.binary_ratio:
            return "closed deals"
        return "deal sizes"


def score(
    binary: list[BinaryPrediction],
    magnitude: list[MagnitudePrediction],
) -> CalibrationReport:
    resolved_b = [b for b in binary if b.outcome is not None]
    resolved_m = [
        m for m in magnitude if m.actual is not None and m.predicted > 0 and m.actual > 0
    ]

    brier = baseline = binary_ratio = None
    if resolved_b:
        brier = sum(
            (b.probability - (1.0 if b.outcome else 0.0)) ** 2 for b in resolved_b
        ) / len(resolved_b)
        baseline = sum(
            (0.5 - (1.0 if b.outcome else 0.0)) ** 2 for b in resolved_b
        ) / len(resolved_b)
        expected = sum(b.probability for b in resolved_b)
        if expected > 0:
            binary_ratio = sum(1.0 for b in resolved_b if b.outcome) / expected

    log_bias = ratio_bias = None
    if resolved_m:
        log_bias = sum(math.log(m.actual / m.predicted) for m in resolved_m) / len(resolved_m)
        ratio_bias = math.exp(log_bias)

    return CalibrationReport(
        n_binary=len(resolved_b),
        brier=brier,
        brier_baseline=baseline,
        n_magnitude=len(resolved_m),
        log_bias=log_bias,
        ratio_bias=ratio_bias,
        haircut=derive_haircut(resolved_b, ratio_bias),
        binary_ratio=binary_ratio,
        buckets=reliability_buckets(resolved_b),
    )


def derive_haircut(
    resolved_binary: list[BinaryPrediction],
    ratio_bias: float | None,
) -> float:
    """Turn measured bias into the multiplier the simulator applies.

    Combines two independent signals — how often predicted-to-close deals
    actually closed, and how large outcomes were relative to forecast — and
    takes the more conservative of the two rather than averaging them. Averaging
    would let a good magnitude score mask a bad conversion score, and conversion
    is the failure mode that actually kills six-month plans.

    Shrinks toward 1.0 when there is little data, so a single unlucky month
    cannot slam the whole engine into pessimism.
    """
    signals: list[tuple[float, float]] = []  # (haircut, weight)

    if resolved_binary:
        predicted = sum(b.probability for b in resolved_binary)
        actual = sum(1.0 for b in resolved_binary if b.outcome)
        if predicted > 0:
            # Two stages of the funnel each carry this bias, so the per-stage
            # correction is the square root of the observed end-to-end ratio.
            end_to_end = actual / predicted
            signals.append((math.sqrt(max(end_to_end, 1e-6)), float(len(resolved_binary))))

    if ratio_bias is not None:
        signals.append((math.sqrt(max(ratio_bias, 1e-6)), 5.0))

    if not signals:
        return 1.0

    raw = min(h for h, _ in signals)
    weight = sum(w for _, w in signals)
    # Shrinkage: needs ~10 observations before the signal is trusted at all.
    confidence = weight / (weight + 10.0)
    blended = 1.0 + confidence * (raw - 1.0)
    return min(max(blended, MIN_HAIRCUT), MAX_HAIRCUT)


def reliability_buckets(
    resolved: list[BinaryPrediction], edges: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.01)
) -> list[dict]:
    """Predicted vs. actual frequency, bucketed — a reliability diagram in text.

    The pattern to look for: if the 70-80% bucket resolves at 40%, you are not
    unlucky, you are systematically calling deals won that are not won.
    """
    out = []
    lo = 0.0
    for hi in edges:
        members = [b for b in resolved if lo <= b.probability < hi]
        if members:
            out.append({
                "range": f"{lo:.0%}-{min(hi, 1.0):.0%}",
                "n": len(members),
                "mean_predicted": round(
                    sum(b.probability for b in members) / len(members), 3
                ),
                "actual_rate": round(
                    sum(1 for b in members if b.outcome) / len(members), 3
                ),
            })
        lo = hi
    return out


def from_ledger(ledger: Ledger) -> CalibrationReport:
    """Score the forecast/outcome pairs recorded in a ledger.

    Pairing is by ``ref``. Log a ``forecast`` event with ``amount`` set to a
    probability in [0, 1] for a binary call or to a dollar figure for a
    magnitude call, then log an ``outcome`` event with the same ``ref`` when it
    resolves.
    """
    forecasts: dict[str, float] = {}
    outcomes: dict[str, float] = {}
    notes: dict[str, str] = {}

    for e in ledger.events():
        if e.type == "forecast" and e.ref:
            forecasts[e.ref] = e.amount
            notes[e.ref] = e.note
        elif e.type == "outcome" and e.ref:
            outcomes[e.ref] = e.amount

    binary: list[BinaryPrediction] = []
    magnitude: list[MagnitudePrediction] = []
    for ref, predicted in forecasts.items():
        actual = outcomes.get(ref)
        # A forecast in [0, 1] is read as a probability; anything larger is a
        # dollar figure. Ambiguous only for sub-dollar predictions, which nobody
        # makes.
        if 0.0 <= predicted <= 1.0:
            binary.append(
                BinaryPrediction(
                    ref=ref,
                    probability=predicted,
                    outcome=None if actual is None else bool(actual >= 0.5),
                    note=notes.get(ref, ""),
                )
            )
        else:
            magnitude.append(
                MagnitudePrediction(
                    ref=ref, predicted=predicted, actual=actual, note=notes.get(ref, "")
                )
            )

    return score(binary, magnitude)
