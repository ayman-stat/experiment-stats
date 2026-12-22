"""Always-valid p-values, so a test can be checked every day without inflating errors.

Uses the mixture sequential probability ratio test (mSPRT) for a difference in
means with a normal mixing distribution, as in Johari, Pekelis and Walsh,
"Always Valid Inference" (2017). The variance of the difference is estimated
from the data at each look, which is accurate for the large groups typical of
customer experiments.
"""

from __future__ import annotations

import numpy as np


def msprt_statistic(diff, var_diff, tau: float) -> np.ndarray:
    """Mixture likelihood ratio against "no effect" at each look.

    diff      observed treatment minus control at each look
    var_diff  variance of that difference at each look
    tau       spread of effects you consider plausible, in outcome units;
              roughly the effect size you care about
    """
    d = np.asarray(diff, dtype=float)
    v = np.asarray(var_diff, dtype=float)
    if tau <= 0:
        raise ValueError("tau must be positive")
    if np.any(v <= 0):
        raise ValueError("var_diff must be positive")
    t2 = tau**2
    log_lr = 0.5 * np.log(v / (v + t2)) + t2 * d**2 / (2 * v * (v + t2))
    return np.exp(log_lr)


def always_valid_pvalues(diff, var_diff, tau: float) -> np.ndarray:
    """Running p-value: min over looks so far of 1 / likelihood ratio, capped at 1.

    Stopping the first time it drops below alpha keeps the false-positive rate
    at or under alpha, however often you look.
    """
    lr = msprt_statistic(diff, var_diff, tau)
    return np.minimum.accumulate(np.minimum(1.0, 1.0 / lr), axis=-1)
