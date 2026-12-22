"""Sample ratio mismatch: did assignment split the traffic as designed?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    observed: tuple[int, ...]
    expected: tuple[float, ...]
    chi2: float
    p_value: float
    mismatch: bool


def srm_test(
    observed: Sequence[int],
    expected_ratios: Sequence[float],
    alpha: float = 0.001,
) -> SRMResult:
    """Chi-square goodness-of-fit test of group counts against the planned split.

    A strict alpha (0.001 by default) is the usual choice: a mismatch means the
    assignment or the logging is broken, and every other result for the test is
    suspect, so it should only fire when the evidence is overwhelming.
    """
    obs = np.asarray(observed, dtype=float)
    ratios = np.asarray(expected_ratios, dtype=float)
    if obs.shape != ratios.shape or obs.ndim != 1 or obs.size < 2:
        raise ValueError("observed and expected_ratios must be 1-D and the same length (>= 2)")
    if np.any(obs < 0) or np.any(ratios <= 0):
        raise ValueError("counts must be >= 0 and ratios > 0")
    if obs.sum() == 0:
        raise ValueError("no observations")
    expected = ratios / ratios.sum() * obs.sum()
    chi2, p = stats.chisquare(obs, expected)
    return SRMResult(
        observed=tuple(int(x) for x in obs),
        expected=tuple(float(x) for x in expected),
        chi2=float(chi2),
        p_value=float(p),
        mismatch=bool(p < alpha),
    )
