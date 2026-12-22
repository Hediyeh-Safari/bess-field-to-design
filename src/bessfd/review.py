"""Calculation review: every design limit checked in one table, with its margin."""
from __future__ import annotations

import pandas as pd


def _row(check: str, value: float, limit: float, unit: str, upper: bool = True) -> dict:
    margin = (limit - value if upper else value - limit) / abs(limit)
    return {"check": check, "value": value, "limit": limit, "unit": unit,
            "rule": "max" if upper else "min", "margin": margin, "pass": margin >= 0}


def review(plant, segments: list[list[dict]], flow: dict, one_out: dict, second: dict,
           fault: dict, required_mwh: float, energies: list[float]) -> pd.DataFrame:
    """Design limits, plus agreement with the independent pandapower solution."""
    flat = [g for f in segments for g in f]
    s_mpt = (flow["p_poi"] ** 2 + flow["q_poi"] ** 2) ** 0.5
    return pd.DataFrame([
        _row("PCS station loading, all in service", flow["station_loading"], 1, "pu"),
        _row("PCS station loading, one station out", one_out["station_loading"], 1, "pu"),
        _row("Main transformer loading at the POI side", s_mpt / plant.mpt_mva, 1, "pu"),
        _row("Highest cable loading after derating", max(g["loading"] for g in flat), 1, "pu"),
        _row("Highest 34.5 kV voltage", flow["v_max"], 1.05, "pu"),
        _row("Lowest 34.5 kV voltage", flow["v_min"], 0.95, "pu", upper=False),
        _row("Highest PCS terminal voltage", flow["v_lv_max"], 1.10, "pu"),
        _row("Smallest cable against fault heating",
             min(g["area_mm2"] for g in flat),
             fault["min_area_mm2"], "mm2", upper=False),
        _row("Lowest POI energy over project life", min(energies), required_mwh, "MWh", upper=False),
        _row("POI power, difference from pandapower",
             abs(flow["p_poi"] - second["p_poi"]) / flow["p_poi"], 0.001, "pu"),
        _row("Losses, difference from pandapower",
             abs(flow["loss_mw"] - second["loss_mw"]) / second["loss_mw"], 0.01, "pu"),
        _row("Fault current, difference from pandapower",
             abs(fault["grid_ka"] - second["grid_ka"]) / second["grid_ka"], 0.001, "pu"),
    ])
