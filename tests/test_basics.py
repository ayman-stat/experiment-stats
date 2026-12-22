import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expstats import (
    analyze_programs,
    benjamini_hochberg,
    cuped,
    difference_in_means,
    mde_mean,
    mde_proportion,
    sample_size_mean,
    sample_size_proportion,
    srm_test,
)


def test_srm_passes_planned_split_and_flags_broken_one():
    assert not srm_test([5000, 5030], [0.5, 0.5]).mismatch
    assert srm_test([5000, 5400], [0.5, 0.5]).mismatch
    assert not srm_test([1000, 9020], [0.1, 0.9]).mismatch


def test_srm_rejects_bad_input():
    with pytest.raises(ValueError):
        srm_test([10, 10], [0.5])
    with pytest.raises(ValueError):
        srm_test([0, 0], [0.5, 0.5])


def test_sample_size_matches_textbook_value():
    # 10% base rate, 10% relative lift, 5% two-sided, 80% power: about 14,750 per group.
    n_c, n_t = sample_size_proportion(0.10, 0.10)
    assert n_c == n_t
    assert 14_600 < n_c < 14_900


def test_unequal_split_needs_more_customers_overall():
    equal = sum(sample_size_proportion(0.10, 0.10))
    holdout = sum(sample_size_proportion(0.10, 0.10, ratio=9))
    assert holdout > 2 * equal


def test_mde_inverts_sample_size():
    n_c, n_t = sample_size_mean(sd=50, mde_absolute=2)
    assert math.isclose(mde_mean(50, n_c, n_t), 2, rel_tol=0.01)
    n_c, n_t = sample_size_proportion(0.2, 0.05)
    assert math.isclose(mde_proportion(0.2, n_c, n_t), 0.01, rel_tol=0.05)


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.2, 2, 400), rng.normal(1.0, 3, 300)
    eff = difference_in_means(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert math.isclose(eff.p_value, ref.pvalue, rel_tol=1e-9)
    assert math.isclose(eff.absolute, a.mean() - b.mean())


def test_cuped_with_useless_covariate_changes_little():
    rng = np.random.default_rng(1)
    n = 4000
    t = rng.random(n) < 0.5
    y = rng.normal(0, 1, n) + 0.1 * t
    eff = cuped(y, rng.normal(size=n), t)
    plain = difference_in_means(y[t], y[~t])
    assert abs(eff.variance_reduction) < 0.01
    assert math.isclose(eff.absolute, plain.absolute, abs_tol=0.01)


def test_cuped_rejects_bad_input():
    with pytest.raises(ValueError):
        cuped([1.0, 2.0, 3.0], [1.0, 2.0], [0, 1, 1])
    with pytest.raises(ValueError):
        cuped([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1, 1, 1])


def test_benjamini_hochberg_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.20])
    q, reject = benjamini_hochberg(p, 0.05)
    np.testing.assert_allclose(q, [0.025, 0.05, 0.05, 0.025, 0.20])
    assert reject.tolist() == [True, True, True, True, False]


def test_benjamini_hochberg_is_never_looser_than_raw():
    p = np.random.default_rng(2).random(200)
    q, _ = benjamini_hochberg(p)
    assert np.all(q >= p - 1e-12)


def _programs(seed=3):
    rng = np.random.default_rng(seed)
    effects = {"winner": 0.04, "loser": -0.04, "flat_a": 0.0, "flat_b": 0.0}
    frames = []
    for name, eff in effects.items():
        n = 20_000
        t = rng.random(n) < 0.9
        y = (rng.random(n) < 0.10 + eff * t).astype(float)
        frames.append(pd.DataFrame({"program": name, "treated": t, "converted": y}))
    return pd.concat(frames, ignore_index=True)


def test_portfolio_decisions():
    out = analyze_programs(_programs(), "program", "treated", "converted", planned_treatment_share=0.9)
    d = dict(zip(out["program"], out["decision"], strict=True))
    assert d["winner"] == "keep"
    assert d["loser"] == "stop"
    assert d["flat_a"] == d["flat_b"] == "no clear effect"


def test_portfolio_flags_broken_assignment():
    df = _programs()
    # Drop half of one program's control group, as a logging bug would.
    bad = df[(df.program == "flat_a") & ~df.treated].sample(frac=0.5, random_state=0).index
    out = analyze_programs(df.drop(bad), "program", "treated", "converted", planned_treatment_share=0.9)
    row = out.set_index("program").loc["flat_a"]
    assert row["decision"] == "check assignment"
    assert np.isnan(row["q_value"])
