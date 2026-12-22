"""Find charge/discharge half-cycles in meter data and integrate their energy.

Sign convention everywhere: positive power = discharge, negative = charge.
Power is normalised by rated energy (unit: 1/h), so integrated energy is in
fractions of rated energy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def step_hours(t_h: np.ndarray, max_gap_h: float) -> np.ndarray:
    """Hours represented by each sample; steps longer than max_gap_h count as zero."""
    dt = np.diff(t_h, append=np.nan)
    dt[~np.isfinite(dt)] = 0.0
    dt[(dt > max_gap_h) | (dt < 0)] = 0.0
    return dt


def half_cycles(
    t_h: np.ndarray,
    power: np.ndarray,
    soc: np.ndarray,
    *,
    p_min: float,
    max_pause_h: float,
    max_gap_h: float,
) -> pd.DataFrame:
    """Split a power trace into charge and discharge half-cycles.

    A half-cycle ends when power reverses, when it stays below ``p_min`` for longer
    than ``max_pause_h``, or when data are missing for longer than ``max_gap_h``.
    """
    dt = step_hours(t_h, max_gap_h)
    sign = np.where(power > p_min, 1, np.where(power < -p_min, -1, 0))
    active = np.flatnonzero(sign != 0)
    if active.size == 0:
        return pd.DataFrame(columns=["kind", "i0", "i1", "t0_h", "t1_h", "soc0", "soc1",
                                     "energy", "p_mean"])
    d = np.diff(active)
    cut = (sign[active][1:] != sign[active][:-1]) | (np.diff(t_h[active]) > max_pause_h)
    # a data hole inside the half-cycle also ends it
    holes = np.cumsum(np.r_[0, (np.diff(t_h) > max_gap_h).astype(int)])
    cut |= (holes[active][1:] != holes[active][:-1]) & (d > 0)
    starts = np.r_[0, np.flatnonzero(cut) + 1]
    ends = np.r_[np.flatnonzero(cut), active.size - 1]
    rows = []
    for a, b in zip(active[starts], active[ends]):
        s = slice(a, b + 1)
        e = float(np.nansum(np.abs(power[s]) * dt[s]))
        hours = float(dt[s].sum())
        rows.append((int(sign[a]), a, b, t_h[a], t_h[b], soc[a], soc[b], e,
                     e / hours if hours > 0 else np.nan))
    return pd.DataFrame(rows, columns=["kind", "i0", "i1", "t0_h", "t1_h", "soc0", "soc1",
                                       "energy", "p_mean"])


def energy_between_soc(
    t_h: np.ndarray, power: np.ndarray, soc: np.ndarray, hi: float, lo: float, max_gap_h: float
) -> float:
    """Energy of one half-cycle while SOC lies in [lo, hi]; NaN if the window is not covered."""
    if not np.isfinite(soc).any() or np.nanmax(soc) < hi or np.nanmin(soc) > lo:
        return np.nan
    dt = step_hours(t_h, max_gap_h)
    inside = (soc <= hi) & (soc >= lo)
    return float(np.nansum(np.abs(power[inside]) * dt[inside]))
