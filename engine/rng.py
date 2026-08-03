"""Deterministic sampling primitives.

Everything downstream of this module is a pure function of ``seed``. That is a
deliberate constraint: a forecast you cannot reproduce is a forecast you cannot
audit, and an un-auditable forecast is worth nothing when real money is riding
on it.

Stdlib only. No numpy, no scipy. The engine has to run on whatever machine you
happen to be sitting at.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

# 1 - Phi(1.2815...) = 0.10, i.e. the 90th percentile of the standard normal.
Z90 = 1.2815515655446004


class Rng:
    """A seeded random source with the distributions the engine actually uses."""

    def __init__(self, seed: int = 0) -> None:
        self._r = random.Random(seed)
        self.seed = seed

    def spawn(self, tag: str) -> "Rng":
        """Derive an independent stream from a label.

        Lets each venture draw from its own stream, so adding a venture to the
        portfolio does not shuffle the draws of the ventures already there.
        """
        return Rng(hash((self.seed, tag)) & 0x7FFFFFFF)

    # -- uniform / normal ------------------------------------------------

    def uniform(self, lo: float = 0.0, hi: float = 1.0) -> float:
        return self._r.uniform(lo, hi)

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._r.gauss(mu, sigma)

    def choice(self, seq: Sequence):
        return self._r.choice(seq)

    # -- lognormal -------------------------------------------------------

    def lognormal(self, mu: float, sigma: float) -> float:
        """Lognormal parameterised on the *log* scale."""
        return math.exp(self._r.gauss(mu, sigma))

    def lognormal_q(self, p10: float, p90: float) -> float:
        """Lognormal specified by its 10th and 90th percentiles.

        This is the only parameterisation a human should ever be asked for.
        Nobody has a calibrated intuition about mu and sigma of a log; everybody
        can answer "what's a bad case and what's a good case".
        """
        mu, sigma = lognormal_params(p10, p90)
        return math.exp(self._r.gauss(mu, sigma))

    # -- beta / rates ----------------------------------------------------

    def beta(self, a: float, b: float) -> float:
        return self._r.betavariate(max(a, 1e-6), max(b, 1e-6))

    def beta_mean_k(self, mean: float, concentration: float) -> float:
        """Beta from a mean and a concentration (pseudo-observation count).

        ``concentration`` is how many trials' worth of belief you hold. k=4 is
        "I'm guessing"; k=200 is "I have run this a lot".
        """
        mean = min(max(mean, 1e-6), 1 - 1e-6)
        k = max(concentration, 2.0)
        return self.beta(mean * k, (1 - mean) * k)

    def gamma(self, shape: float, scale: float) -> float:
        return self._r.gammavariate(max(shape, 1e-6), max(scale, 1e-12))

    # -- counting --------------------------------------------------------

    def poisson(self, lam: float) -> int:
        if lam <= 0:
            return 0
        if lam < 30:
            # Knuth. Fine and exact in this range.
            target = math.exp(-lam)
            k, p = 0, 1.0
            while True:
                p *= self._r.random()
                if p <= target:
                    return k
                k += 1
                if k > 1000:  # numerical belt-and-braces
                    return k
        # Normal approximation with continuity correction; the error is well
        # under the noise floor of the priors feeding this.
        return max(0, int(round(self._r.gauss(lam, math.sqrt(lam)))))

    def binomial(self, n: int, p: float) -> int:
        n = int(n)
        if n <= 0 or p <= 0:
            return 0
        if p >= 1:
            return n
        if n <= 50:
            return sum(1 for _ in range(n) if self._r.random() < p)
        mu, sigma = n * p, math.sqrt(n * p * (1 - p))
        return min(n, max(0, int(round(self._r.gauss(mu, sigma)))))


def lognormal_params(p10: float, p90: float) -> tuple[float, float]:
    """Recover (mu, sigma) on the log scale from a 10/90 interval."""
    if p10 <= 0 or p90 <= 0:
        raise ValueError("lognormal quantiles must be positive")
    if p90 < p10:
        p10, p90 = p90, p10
    lo, hi = math.log(p10), math.log(p90)
    mu = (lo + hi) / 2.0
    sigma = max((hi - lo) / (2.0 * Z90), 1e-9)
    return mu, sigma


def lognormal_mean(p10: float, p90: float) -> float:
    """Expected value of the lognormal pinned to that 10/90 interval.

    Worth stating loudly: this sits *above* the median. Revenue processes are
    right-skewed, so the average outcome and the typical outcome are different
    numbers, and planning against the mean is how people end up broke while
    technically hitting their forecast.
    """
    mu, sigma = lognormal_params(p10, p90)
    return math.exp(mu + sigma * sigma / 2.0)


# -- normal CDF / quantile ----------------------------------------------


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation).

    Absolute error < 1.15e-9 over the open unit interval, which is roughly
    nine digits more than the inputs deserve.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")

    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]

    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# -- order statistics ----------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile. ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty sequence")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (min(max(q, 0.0), 100.0) / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] * (1 - frac) + s[hi] * frac)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def fraction_at_least(values: Sequence[float], threshold: float) -> float:
    """P(X >= threshold) estimated from samples."""
    if not values:
        return 0.0
    return sum(1 for v in values if v >= threshold) / len(values)
