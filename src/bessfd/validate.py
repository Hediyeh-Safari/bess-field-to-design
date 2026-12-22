"""Reproduce the published capacity tests of the PSE Glacier battery (PNNL-29378)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .segments import energy_between_soc, half_cycles, step_hours

# PNNL-29378 (2019), Table 2.5: discharge energy over rated energy
PUBLISHED_ENERGY = {
    ("baseline", "C/2.2"): 0.66, ("after cycle 1", "C/2.2"): 0.61, ("after cycle 2", "C/2.2"): 0.52,
    ("baseline", "C/4"): 0.66, ("after cycle 1", "C/4"): 0.62, ("after cycle 2", "C/4"): 0.54,
    ("baseline", "C/6"): 0.66, ("after cycle 1", "C/6"): 0.61, ("after cycle 2", "C/6"): 0.62,
}
# Tables 2.2 to 2.4, "RTE No Aux (%)"
PUBLISHED_RTE_NO_AUX = {"C/2.2": 0.88, "C/4": 0.85, "C/6": 0.90}

GAP_H = 0.05


def capacity_cycles(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every half-cycle in the test periods that runs at a test rate through the SOC window."""
    t, p, soc = (d[c].to_numpy() for c in ("HoursElapsed", "ac", "soc"))
    lo, hi = cfg["soc_window"]
    h = half_cycles(t, p, soc, p_min=0.02, max_pause_h=0.1, max_gap_h=GAP_H)
    rows = []
    for r in h.itertuples():
        phase = next((k for k, (a, b) in cfg["phases_days"].items() if a <= r.t0_h / 24 < b), None)
        rate = next((k for k, v in cfg["rates_per_h"].items()
                     if abs(r.p_mean / v - 1) <= cfg["rate_tolerance"]), None)
        s = slice(r.i0, r.i1 + 1)
        if phase is None or rate is None or not np.isfinite(soc[s]).any():
            continue
        e = energy_between_soc(t[s], p[s], soc[s], hi, lo, GAP_H)
        if np.isfinite(e):
            rows.append({"phase": phase, "rate": rate, "kind": r.kind, "day": r.t0_h / 24, "energy": e})
    return pd.DataFrame(rows)


def compare(cycles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computed against published values: discharge energy, and efficiency without auxiliaries."""
    m = cycles.groupby(["phase", "rate", "kind"])["energy"].agg(["median", "size"])
    energy = pd.DataFrame([
        {"phase": ph, "rate": ra, "computed": m.loc[(ph, ra, 1), "median"],
         "cycles": int(m.loc[(ph, ra, 1), "size"]), "published": v}
        for (ph, ra), v in PUBLISHED_ENERGY.items() if (ph, ra, 1) in m.index])
    energy["difference"] = energy["computed"] - energy["published"]
    rte = pd.DataFrame([
        {"rate": ra, "computed": m.loc[("baseline", ra, 1), "median"]
         / m.loc[("baseline", ra, -1), "median"], "published": v}
        for ra, v in PUBLISHED_RTE_NO_AUX.items()])
    rte["difference"] = rte["computed"] - rte["published"]
    return energy, rte


def step_response(d: pd.DataFrame, *, min_step: float, reach: float, hold: int) -> dict:
    """How fast AC power follows a set-point step that is then held for ``hold`` samples.

    The record has one sample every 10 s, so faster behaviour is not visible. Steps that
    never reach the target are mostly power limits near full or empty, not slow control.
    """
    t, p, r = (d[c].to_numpy() for c in ("HoursElapsed", "ac", "target"))
    dt = step_hours(t, GAP_H)
    counts, missed = [], 0
    for k in np.flatnonzero(np.abs(np.diff(r)) >= min_step) + 1:
        w = slice(k, k + hold)
        seen = slice(k - 1, k + hold)
        if (k + hold >= len(t) or not np.isfinite(p[seen]).all() or not (dt[seen] > 0).all()
                or np.ptp(r[w]) > 0.02 * min_step or abs(r[k] - p[k - 1]) < min_step / 2):
            continue
        done = (p[w] - p[k - 1]) / (r[k] - p[k - 1]) >= reach
        if done.any():
            counts.append(int(np.argmax(done)))
        else:
            missed += 1
    c, n = np.array(counts), len(counts) + missed
    return {"steps": n, "same_sample": float((c == 0).sum() / n),
            "within_one_sample": float((c <= 1).sum() / n), "never_reached": missed / n}
