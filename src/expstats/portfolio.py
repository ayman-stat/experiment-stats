"""Read out many holdout programs at once, the way a CVM team reviews them."""

from __future__ import annotations

import numpy as np
import pandas as pd

from expstats.estimators import cuped, difference_in_means
from expstats.multiple import benjamini_hochberg
from expstats.srm import srm_test


def analyze_programs(
    df: pd.DataFrame,
    program: str,
    treated: str,
    outcome: str,
    covariates: list[str] | None = None,
    planned_treatment_share: float | dict = 0.5,
    alpha: float = 0.05,
    fdr: float = 0.05,
) -> pd.DataFrame:
    """One row per program: assignment check, lift, interval, and a decision.

    planned_treatment_share  share of each program's customers meant to get the
                             offer (0.9 for a 10% holdout); a dict per program
                             if the plans differ.
    Decisions use Benjamini-Hochberg across all programs, because with hundreds
    of programs a plain 5% threshold would crown some winners by luck alone.
    A program that fails the assignment check gets no decision.
    """
    rows = []
    for name, g in df.groupby(program, sort=True):
        share = (
            planned_treatment_share[name]
            if isinstance(planned_treatment_share, dict)
            else planned_treatment_share
        )
        t = g[treated].astype(bool).to_numpy()
        y = g[outcome].to_numpy(dtype=float)
        srm = srm_test([int((~t).sum()), int(t.sum())], [1 - share, share])
        if covariates:
            eff = cuped(y, g[covariates].to_numpy(dtype=float), t, alpha=alpha)
        else:
            eff = difference_in_means(y[t], y[~t], alpha=alpha)
        rows.append(
            {
                "program": name,
                "n_control": eff.n_control,
                "n_treatment": eff.n_treatment,
                "srm_p": srm.p_value,
                "srm_mismatch": srm.mismatch,
                "mean_control": eff.mean_control,
                "lift_abs": eff.absolute,
                "lift_abs_lo": eff.absolute_ci[0],
                "lift_abs_hi": eff.absolute_ci[1],
                "lift_rel": eff.relative,
                "p_value": eff.p_value,
                "variance_reduction": eff.variance_reduction,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    valid = ~out["srm_mismatch"].to_numpy()
    q = np.full(len(out), np.nan)
    reject = np.zeros(len(out), dtype=bool)
    if valid.any():
        q[valid], reject[valid] = benjamini_hochberg(out.loc[valid, "p_value"].to_numpy(), fdr)
    out["q_value"] = q
    out["decision"] = np.select(
        [~valid, reject & (out["lift_abs"] > 0), reject & (out["lift_abs"] < 0)],
        ["check assignment", "keep", "stop"],
        default="no clear effect",
    )
    return out
