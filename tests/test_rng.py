import math

import pytest

from engine.rng import (
    Rng,
    fraction_at_least,
    lognormal_mean,
    lognormal_params,
    norm_cdf,
    norm_ppf,
    percentile,
)


def test_lognormal_params_recover_quantiles():
    mu, sigma = lognormal_params(1000, 9000)
    # Push the parameters back through the quantile function.
    assert math.exp(mu - 1.2815515655446004 * sigma) == pytest.approx(1000, rel=1e-9)
    assert math.exp(mu + 1.2815515655446004 * sigma) == pytest.approx(9000, rel=1e-9)


def test_lognormal_params_orders_arguments():
    assert lognormal_params(9000, 1000) == lognormal_params(1000, 9000)


def test_lognormal_params_rejects_nonpositive():
    with pytest.raises(ValueError):
        lognormal_params(0, 100)


def test_lognormal_mean_exceeds_median():
    """Right skew: the average outcome is above the typical one.

    Planning against the mean is how a forecast is technically met and the
    operator is still broke.
    """
    p10, p90 = 1000, 9000
    mu, _ = lognormal_params(p10, p90)
    assert lognormal_mean(p10, p90) > math.exp(mu)


def test_norm_ppf_known_values():
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    assert norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-6)
    assert norm_ppf(0.9) == pytest.approx(1.281551566, abs=1e-6)
    assert norm_ppf(0.01) == pytest.approx(-2.326347874, abs=1e-6)


def test_norm_ppf_inverts_cdf():
    for p in (0.001, 0.02, 0.1, 0.35, 0.5, 0.77, 0.98, 0.9995):
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-9)


def test_norm_ppf_rejects_out_of_range():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            norm_ppf(bad)


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([10], 50) == 10


def test_percentile_rejects_empty():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_fraction_at_least():
    assert fraction_at_least([1, 2, 3, 4], 3) == 0.5
    assert fraction_at_least([], 3) == 0.0


def test_rng_is_reproducible():
    """The whole audit story rests on this."""
    a = [Rng(42).lognormal_q(100, 1000) for _ in range(3)]
    b = [Rng(42).lognormal_q(100, 1000) for _ in range(3)]
    assert a == b


def test_rng_spawn_streams_are_independent():
    parent = Rng(7)
    x = [parent.spawn("alpha").normal() for _ in range(5)]
    y = [parent.spawn("beta").normal() for _ in range(5)]
    assert x != y
    # Same tag, same stream — adding a venture must not reshuffle the others.
    assert parent.spawn("alpha").normal() == Rng(7).spawn("alpha").normal()


def test_poisson_mean_is_right():
    r = Rng(1)
    for lam in (0.5, 5.0, 45.0):
        draws = [r.poisson(lam) for _ in range(4000)]
        assert sum(draws) / len(draws) == pytest.approx(lam, rel=0.12)
        assert all(d >= 0 for d in draws)


def test_poisson_zero_lambda():
    assert Rng(1).poisson(0) == 0
    assert Rng(1).poisson(-3) == 0


def test_binomial_mean_and_bounds():
    r = Rng(2)
    for n, p in ((10, 0.3), (200, 0.15)):
        draws = [r.binomial(n, p) for _ in range(2000)]
        assert sum(draws) / len(draws) == pytest.approx(n * p, rel=0.12)
        assert all(0 <= d <= n for d in draws)


def test_binomial_edges():
    r = Rng(3)
    assert r.binomial(0, 0.5) == 0
    assert r.binomial(10, 0) == 0
    assert r.binomial(10, 1) == 10


def test_beta_mean_k_respects_mean():
    r = Rng(4)
    draws = [r.beta_mean_k(0.2, 50) for _ in range(3000)]
    assert sum(draws) / len(draws) == pytest.approx(0.2, abs=0.02)
    assert all(0 <= d <= 1 for d in draws)


def test_beta_mean_k_concentration_narrows_spread():
    """More evidence must mean a tighter prior, or the evidence labels are decoration."""
    r = Rng(5)
    loose = [r.beta_mean_k(0.3, 3) for _ in range(2000)]
    tight = [r.beta_mean_k(0.3, 300) for _ in range(2000)]

    def spread(xs):
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    assert spread(tight) < spread(loose)
