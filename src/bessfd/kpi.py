"""Operating KPIs from string-level telemetry (availability, capacity, efficiency)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .segments import half_cycles, step_hours


def dispatch_mask(power: np.ndarray, p_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Times when the plant is being used, judged by the median string power."""
    has = np.isfinite(power).any(axis=1)
    med = np.full(power.shape[0], np.nan)
    med[has] = np.nanmedian(power[has], axis=1)
    return np.abs(np.nan_to_num(med)) > p_min, med


def string_state(power: np.ndarray, soc: np.ndarray, *, p_min: float, p_zero: float,
                 soc_empty: float, soc_full: float) -> np.ndarray:
    """Label each string and sample.

    0 not dispatched, 1 running, 2 offline, 3 idle because empty or full, 4 no data.
    Only state 2 counts against availability. State 3 is an energy limit, not a fault.
    """
    active, med = dispatch_mask(power, p_min)
    state = np.zeros(power.shape, dtype=np.int8)
    a = active[:, None]
    idle = np.abs(power) < p_zero
    limited = idle & (((med[:, None] > 0) & (soc <= soc_empty))
                      | ((med[:, None] < 0) & (soc >= soc_full)))
    state[a & ~idle] = 1
    state[a & idle] = 2
    state[a & limited] = 3
    state[a & ~np.isfinite(power)] = 4
    return state


def availability(state: np.ndarray) -> np.ndarray:
    """Share of dispatched samples in which each string was not offline."""
    counted = np.isin(state, (1, 2, 3)).sum(axis=0)
    return 1 - (state == 2).sum(axis=0) / counted


def string_capacity(t_h: np.ndarray, power: np.ndarray, soc: np.ndarray, names: list[str],
                    *, p_min: float, min_dsoc: float, max_gap_h: float) -> pd.DataFrame:
    """Usable AC discharge capacity: energy delivered divided by the SOC change.

    The string SOC in this data set is remaining energy over *current* full-pack energy,
    so energy / dSOC tracks the capacity that is left, per unit of system rated energy.
    """
    frames = []
    for k, name in enumerate(names):
        h = half_cycles(t_h, power[:, k], soc[:, k], p_min=p_min, max_pause_h=0.5,
                        max_gap_h=max_gap_h)
        h = h[(h["kind"] == 1) & (h["soc0"] - h["soc1"] >= min_dsoc)]
        frames.append(pd.DataFrame({"string": name, "day": h["t0_h"] / 24,
                                    "soc0": h["soc0"], "soc1": h["soc1"], "energy": h["energy"],
                                    "capacity": h["energy"] / (h["soc0"] - h["soc1"])}))
    return pd.concat(frames, ignore_index=True)


def round_trip(t_h: np.ndarray, power: np.ndarray, aux: np.ndarray, max_gap_h: float) -> dict:
    """Energy out over energy in, without and with the separately metered auxiliary load.

    The auxiliary meter starts later than the main meter, so the efficiency with
    auxiliaries uses only the samples where both report.
    """
    dt = step_hours(t_h, max_gap_h)

    def flows(k: np.ndarray) -> tuple[float, float]:
        return (float((np.clip(power[k], 0, None) * dt[k]).sum()),
                float((np.clip(-power[k], 0, None) * dt[k]).sum()))

    out, inn = flows(np.isfinite(power))
    both = np.isfinite(power) & np.isfinite(aux)
    out_b, in_b = flows(both)
    load = float((aux[both] * dt[both]).sum())
    return {"energy_out": out, "energy_in": inn, "rte": out / inn if inn > 0 else np.nan,
            "energy_aux": load if both.any() else np.nan,
            "rte_with_aux": out_b / (in_b + load) if in_b > 0 else np.nan}


def soc_resets(t_h: np.ndarray, power: np.ndarray, soc: np.ndarray, *, p_zero: float,
               min_jump: float, max_gap_h: float) -> pd.DataFrame:
    """SOC steps while a string is at rest: the BMS correcting its own estimate."""
    dt = np.diff(t_h)
    jump = np.diff(soc)
    rest = (np.abs(power[1:]) < p_zero) & (np.abs(power[:-1]) < p_zero)
    i = np.flatnonzero(rest & (dt <= max_gap_h) & (np.abs(jump) >= min_jump))
    return pd.DataFrame({"day": t_h[i + 1] / 24, "soc_before": soc[i], "jump": jump[i]})


def theil_sen(x: np.ndarray, y: np.ndarray) -> float:
    """Median of pairwise slopes; robust to outliers."""
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx != 0
    return float(np.median((y[j] - y[i])[ok] / dx[ok]))


def fade_per_year(cap: pd.DataFrame, *, bin_days: int, min_per_bin: int, seed: int,
                  n_boot: int) -> tuple[pd.DataFrame, dict]:
    """Yearly capacity loss per string, and a fleet median with a bootstrap over strings."""
    c = cap.assign(bin=(cap["day"] // bin_days))
    g = c.groupby(["string", "bin"])["capacity"].agg(["median", "size"]).reset_index()
    g = g[g["size"] >= min_per_bin]
    g["day"] = (g["bin"] + 0.5) * bin_days
    rows = []
    for s, x in g.groupby("string"):
        if len(x) < 5:
            continue
        slope = theil_sen(x["day"].to_numpy(), x["median"].to_numpy())
        start = float(np.median(x["median"] - slope * x["day"])) + slope * x["day"].min()
        rows.append((s, start, slope * 365.25, slope * 365.25 / start,
                     x["day"].max() - x["day"].min()))
    per = pd.DataFrame(rows, columns=["string", "capacity_start", "slope_per_year",
                                      "fade_rate_per_year", "span_days"])
    r = per["fade_rate_per_year"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(r, size=(n_boot, r.size)), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return per, {"median": float(np.median(r)), "ci95": [float(lo), float(hi)],
                 "strings": int(r.size)}
