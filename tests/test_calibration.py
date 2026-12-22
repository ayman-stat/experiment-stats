"""Simulation checks: the intervals and tests do what they claim.

Each test runs a few thousand synthetic experiments with a fixed seed. The
bands are wide enough to pass for any correct implementation and narrow enough
to fail for a wrong one (for example a pooled-variance interval under unequal
splits, or naive repeated peeking).
"""

import numpy as np

from expstats import always_valid_pvalues, cuped, difference_in_means

SIMS = 2000


def test_aa_false_positive_rate_is_about_five_percent():
    rng = np.random.default_rng(10)
    hits = sum(
        difference_in_means(rng.exponential(1, 300), rng.exponential(1, 300)).p_value < 0.05
        for _ in range(SIMS)
    )
    assert 0.035 < hits / SIMS < 0.065


def test_interval_coverage_with_unequal_groups_and_variances():
    rng = np.random.default_rng(11)
    covered = 0
    for _ in range(SIMS):
        eff = difference_in_means(rng.normal(0.3, 3, 900), rng.normal(0.0, 1, 100))
        covered += eff.absolute_ci[0] <= 0.3 <= eff.absolute_ci[1]
    assert 0.935 < covered / SIMS < 0.965


def test_relative_lift_coverage():
    rng = np.random.default_rng(12)
    covered = 0
    for _ in range(SIMS):
        t = (rng.random(5000) < 0.11).astype(float)
        c = (rng.random(5000) < 0.10).astype(float)
        lo, hi = difference_in_means(t, c).relative_ci
        covered += lo <= 0.10 <= hi
    assert 0.93 < covered / SIMS < 0.97


def test_cuped_cuts_variance_by_rho_squared_and_stays_unbiased():
    rng = np.random.default_rng(13)
    rho, n, effect = 0.7, 2000, 0.05
    estimates, reductions, covered = [], [], 0
    for _ in range(500):
        x = rng.normal(size=n)
        t = rng.random(n) < 0.5
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n) + effect * t
        eff = cuped(y, x, t)
        estimates.append(eff.absolute)
        reductions.append(eff.variance_reduction)
        covered += eff.absolute_ci[0] <= effect <= eff.absolute_ci[1]
    assert abs(np.mean(reductions) - rho**2) < 0.02
    assert abs(np.mean(estimates) - effect) < 0.005
    assert 0.92 < covered / 500 < 0.97


def _peeking(rng, sims, looks, per_look):
    """A/A tests checked after every batch: diff and variance at each look."""
    t = rng.normal(size=(sims, looks * per_look))
    c = rng.normal(size=(sims, looks * per_look))
    n = per_look * np.arange(1, looks + 1)
    idx = n - 1
    diff = np.cumsum(t, axis=1)[:, idx] / n - np.cumsum(c, axis=1)[:, idx] / n
    var = 2.0 / n
    return diff, np.broadcast_to(var, diff.shape)


def test_naive_peeking_inflates_errors_but_msprt_does_not():
    rng = np.random.default_rng(14)
    diff, var = _peeking(rng, sims=4000, looks=20, per_look=100)
    naive = (np.abs(diff / np.sqrt(var)) > 1.96).any(axis=1).mean()
    always_valid = (always_valid_pvalues(diff, var, tau=0.1)[:, -1] < 0.05).mean()
    assert naive > 0.15
    assert always_valid <= 0.05


def test_msprt_still_finds_a_real_effect():
    rng = np.random.default_rng(15)
    diff, var = _peeking(rng, sims=1000, looks=20, per_look=100)
    diff = diff + 0.15
    power = (always_valid_pvalues(diff, var, tau=0.1)[:, -1] < 0.05).mean()
    assert power > 0.8
