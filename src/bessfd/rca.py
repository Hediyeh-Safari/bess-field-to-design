"""Outage events, common-cause grouping and evidence for root-cause work.

The public data have no alarm log or work orders. The output is therefore an evidence
category for each event ("what the measurements show"), never a confirmed root cause.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def outage_events(t_h: np.ndarray, state: np.ndarray, power: np.ndarray, target: np.ndarray,
                  soc: np.ndarray, temp: np.ndarray, names: list[str], *, min_samples: int,
                  lookback: int, target_zero: float, temp_valid: tuple[float, float]) -> pd.DataFrame:
    """One row per string outage. An outage lasts until the string runs again when dispatched."""
    temp = np.where((temp > temp_valid[0]) & (temp < temp_valid[1]), temp, np.nan)
    rows = []
    for k, name in enumerate(names):
        used = np.flatnonzero(np.isin(state[:, k], (1, 2, 3)))
        off = state[used, k] == 2
        edge = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
        for a, b in zip(edge[::2], edge[1::2]):
            if b - a < min_samples:
                continue
            idx = used[a:b]
            i = idx[0]
            before = slice(max(0, i - lookback), i + 1)
            others = np.delete(temp[before], k, axis=1)
            own = temp[before, k]
            excess = (np.nanmax(own) - np.nanmedian(others)
                      if np.isfinite(own).any() and np.isfinite(others).any() else np.nan)
            peers = np.delete(power[idx], k, axis=1)
            rows.append({
                "string": name, "block": name.split("-")[0],
                "start_h": t_h[i], "end_h": t_h[idx[-1]], "samples": b - a,
                "lost_energy": float(np.nansum(np.abs(np.nanmedian(peers, axis=1)))
                                     * np.median(np.diff(t_h))),
                "charging": bool(np.nanmedian(peers[0]) < 0),
                "soc_start": soc[i, k], "temp_excess_c": excess,
                "command_removed": bool(np.nanmedian(np.abs(target[idx, k])) < target_zero),
            })
    ev = pd.DataFrame(rows).sort_values("start_h", ignore_index=True)
    return ev


def common_cause(events: pd.DataFrame, window_h: float, outlast_factor: float) -> pd.DataFrame:
    """Group outages that start together; many strings at once point upstream of the string.

    A string that stays off ``outlast_factor`` times longer than its group's median has a
    problem of its own on top of the shared trip, so it is marked separately.
    """
    ev = events.sort_values("start_h", ignore_index=True).copy()
    ev["group"] = (ev["start_h"].diff() > window_h).cumsum()
    size = ev.groupby("group")["string"].nunique()
    blocks = ev.groupby("group")["block"].nunique()
    ev["group_strings"] = ev["group"].map(size)
    ev["group_blocks"] = ev["group"].map(blocks)
    typical = ev.groupby("group")["samples"].transform("median")
    ev["outlasted"] = (ev["group_strings"] >= 2) & (ev["samples"] > outlast_factor * typical)
    return ev


def evidence_category(events: pd.DataFrame, *, hot_excess_c: float, soc_edge: float) -> pd.Series:
    """Assign the first matching evidence category, from most to least specific scope."""
    e = events
    conditions = [
        e["outlasted"],
        e["group_blocks"] >= 2,
        e["group_strings"] >= 2,
        e["temp_excess_c"] >= hot_excess_c,
        (e["soc_start"] <= soc_edge) | (e["soc_start"] >= 1 - soc_edge),
    ]
    labels = ["stayed off after a shared trip", "several blocks together", "one block together",
              "single string, hotter than peers", "single string, near SOC limit"]
    return pd.Series(np.select(conditions, labels, default="single string, no visible precursor"),
                     index=e.index, name="evidence")


def pareto(events: pd.DataFrame) -> pd.DataFrame:
    p = (events.groupby("evidence")
         .agg(events=("string", "size"), lost_energy=("lost_energy", "sum"))
         .sort_values("lost_energy", ascending=False))
    p["share"] = p["lost_energy"] / p["lost_energy"].sum()
    return p.reset_index()
