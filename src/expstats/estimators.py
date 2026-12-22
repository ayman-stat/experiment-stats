"""Treatment effects with confidence intervals, plain and CUPED-adjusted."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Effect:
    """Treatment minus control, absolute and relative to the control mean."""

    mean_control: float
    mean_treatment: float
    n_control: int
    n_treatment: int
    absolute: float
    absolute_ci: tuple[float, float]
    relative: float
    relative_ci: tuple[float, float]
    p_value: float
    variance_reduction: float = 0.0

    @property
    def significant(self) -> bool:
        lo, hi = self.absolute_ci
        return lo > 0 or hi < 0


def _clean(a) -> np.ndarray:
    x = np.asarray(a, dtype=float).ravel()
    if x.size < 2:
        raise ValueError("each group needs at least two observations")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    return x


def _effect(
    y_t: np.ndarray,
    y_c: np.ndarray,
    alpha: float,
    mean_t: float,
    mean_c: float,
    variance_reduction: float = 0.0,
) -> Effect:
    n_t, n_c = y_t.size, y_c.size
    v_t, v_c = y_t.var(ddof=1) / n_t, y_c.var(ddof=1) / n_c
    diff = mean_t - mean_c
    se = float(np.sqrt(v_t + v_c))
    if se == 0:
        p = 1.0 if diff == 0 else 0.0
        abs_ci = (diff, diff)
    else:
        # Welch-Satterthwaite degrees of freedom; close to normal for large groups.
        df = (v_t + v_c) ** 2 / (v_t**2 / (n_t - 1) + v_c**2 / (n_c - 1))
        q = stats.t.ppf(1 - alpha / 2, df)
        abs_ci = (diff - q * se, diff + q * se)
        p = float(2 * stats.t.sf(abs(diff) / se, df))

    if mean_c == 0:
        rel, rel_ci = float("nan"), (float("nan"), float("nan"))
    else:
        # Delta method for the ratio of two independent means.
        ratio = mean_t / mean_c
        se_ratio = np.sqrt(v_t / mean_c**2 + mean_t**2 * v_c / mean_c**4)
        z = stats.norm.ppf(1 - alpha / 2)
        rel = ratio - 1
        rel_ci = (rel - z * se_ratio, rel + z * se_ratio)

    return Effect(
        mean_control=float(mean_c),
        mean_treatment=float(mean_t),
        n_control=n_c,
        n_treatment=n_t,
        absolute=float(diff),
        absolute_ci=(float(abs_ci[0]), float(abs_ci[1])),
        relative=float(rel),
        relative_ci=(float(rel_ci[0]), float(rel_ci[1])),
        p_value=float(p),
        variance_reduction=float(variance_reduction),
    )


def difference_in_means(treatment, control, alpha: float = 0.05) -> Effect:
    """Welch interval for the difference in means. Works for 0/1 outcomes too."""
    y_t, y_c = _clean(treatment), _clean(control)
    return _effect(y_t, y_c, alpha, y_t.mean(), y_c.mean())


def cuped(
    y,
    covariates,
    treated,
    alpha: float = 0.05,
) -> Effect:
    """CUPED: remove the part of the outcome that pre-experiment data already predicts.

    `covariates` must be measured before assignment (last year's spend, tenure,
    recency). One column gives the classic CUPED of Deng et al. (2013); several
    columns give the regression version. Theta is fitted on both groups pooled,
    so it cannot absorb the treatment effect, and the covariates are centred so
    the adjusted means stay on the original scale.

    Relative lift is reported against the unadjusted control mean.
    """
    y = _clean(y)
    t = np.asarray(treated).astype(bool).ravel()
    x = np.asarray(covariates, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != y.size or t.size != y.size:
        raise ValueError("y, covariates and treated must have the same length")
    if not np.all(np.isfinite(x)):
        raise ValueError("covariates must be finite")
    if t.all() or (~t).all():
        raise ValueError("need both treated and control units")

    xc = x - x.mean(axis=0)
    theta, *_ = np.linalg.lstsq(xc, y - y.mean(), rcond=None)
    y_adj = y - xc @ theta

    var_raw = y.var(ddof=1)
    reduction = 0.0 if var_raw == 0 else 1 - y_adj.var(ddof=1) / var_raw

    y_t, y_c = y_adj[t], y_adj[~t]
    eff = _effect(y_t, y_c, alpha, y_t.mean(), y_c.mean(), reduction)
    # Express the relative lift against the raw control mean, which is what a
    # stakeholder means by "lift"; the adjusted control mean is not a real number
    # anyone observed.
    raw_c = y[~t].mean()
    if raw_c == 0:
        return eff
    se_abs = (eff.absolute_ci[1] - eff.absolute_ci[0]) / (2 * stats.norm.ppf(1 - alpha / 2))
    rel = eff.absolute / raw_c
    half = stats.norm.ppf(1 - alpha / 2) * se_abs / abs(raw_c)
    return Effect(
        mean_control=float(raw_c),
        mean_treatment=float(raw_c + eff.absolute),
        n_control=eff.n_control,
        n_treatment=eff.n_treatment,
        absolute=eff.absolute,
        absolute_ci=eff.absolute_ci,
        relative=float(rel),
        relative_ci=(float(rel - half), float(rel + half)),
        p_value=eff.p_value,
        variance_reduction=eff.variance_reduction,
    )
