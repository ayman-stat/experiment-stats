"""Sample size and minimum detectable effect for two-group tests.

`ratio` is treatment size divided by control size. A holdout program that keeps
10% of customers as control has ratio = 9.
"""

from __future__ import annotations

import math

from scipy import stats


def _z(alpha: float, power: float) -> float:
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    return stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def sample_size_proportion(
    p_control: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> tuple[int, int]:
    """Customers needed in (control, treatment) to detect a relative lift in a rate."""
    if not 0 < p_control < 1:
        raise ValueError("p_control must be in (0, 1)")
    p_treat = p_control * (1 + mde_relative)
    if not 0 < p_treat < 1 or mde_relative == 0:
        raise ValueError("mde_relative gives an impossible or zero treatment rate")
    var = p_control * (1 - p_control) + p_treat * (1 - p_treat) / ratio
    n_control = math.ceil(_z(alpha, power) ** 2 * var / (p_treat - p_control) ** 2)
    return n_control, math.ceil(n_control * ratio)


def sample_size_mean(
    sd: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> tuple[int, int]:
    """Customers needed in (control, treatment) to detect an absolute change in a mean."""
    if sd <= 0 or mde_absolute == 0:
        raise ValueError("sd must be > 0 and mde_absolute non-zero")
    n_control = math.ceil(_z(alpha, power) ** 2 * sd**2 * (1 + 1 / ratio) / mde_absolute**2)
    return n_control, math.ceil(n_control * ratio)


def mde_proportion(
    p_control: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest absolute change in a rate the design can detect (approximation at p_control)."""
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("group sizes must be positive")
    se = math.sqrt(p_control * (1 - p_control) * (1 / n_control + 1 / n_treatment))
    return _z(alpha, power) * se


def mde_mean(
    sd: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest absolute change in a mean the design can detect."""
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("group sizes must be positive")
    return _z(alpha, power) * sd * math.sqrt(1 / n_control + 1 / n_treatment)
