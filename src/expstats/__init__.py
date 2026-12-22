"""Statistics for A/B tests and holdout programs."""

from expstats.estimators import Effect, cuped, difference_in_means
from expstats.multiple import benjamini_hochberg
from expstats.portfolio import analyze_programs
from expstats.power import mde_mean, mde_proportion, sample_size_mean, sample_size_proportion
from expstats.sequential import always_valid_pvalues, msprt_statistic
from expstats.srm import SRMResult, srm_test

__all__ = [
    "Effect",
    "SRMResult",
    "always_valid_pvalues",
    "analyze_programs",
    "benjamini_hochberg",
    "cuped",
    "difference_in_means",
    "mde_mean",
    "mde_proportion",
    "msprt_statistic",
    "sample_size_mean",
    "sample_size_proportion",
    "srm_test",
]

__version__ = "0.1.0"
