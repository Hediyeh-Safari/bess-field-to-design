"""Energy sizing at the point of interconnection (POI) with augmentation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnergyBasis:
    """How one battery block turns into energy at the POI."""

    block_mwh: float            # rated energy of one battery block
    usable_start: float         # AC-usable share of rated energy at the start of life
    network_efficiency: float   # PCS terminals to POI at rated discharge
    aux_mw_per_mwh: float       # auxiliary power per MWh of installed rated energy
    duration_h: float

    def poi_mwh(self, blocks: float, retained_blocks: float) -> float:
        """POI energy of a fleet; auxiliaries are fed from the plant while discharging."""
        gross = retained_blocks * self.block_mwh * self.usable_start * self.network_efficiency
        return gross - blocks * self.block_mwh * self.aux_mw_per_mwh * self.duration_h


def fleet_energy(basis: EnergyBasis, purchases: list[tuple[float, int]], year: float,
                 retention: Callable[[float], float]) -> float:
    live = [(y, n) for y, n in purchases if y <= year]
    return basis.poi_mwh(sum(n for _, n in live), sum(n * retention(year - y) for y, n in live))


def plan(basis: EnergyBasis, required_mwh: float, life_years: int, interval: int,
         retention: Callable[[float], float]) -> list[tuple[float, int]]:
    """Buy just enough blocks at each step to hold the requirement until the next step."""
    purchases: list[tuple[float, int]] = []
    for start in range(0, life_years, interval):
        end = min(start + interval, life_years)
        have = fleet_energy(basis, purchases, end, retention)
        per_block = basis.poi_mwh(1, retention(end - start))
        if per_block <= 0:
            raise ValueError("a new block delivers no net energy by the end of the interval")
        need = int(np.ceil(max(0.0, required_mwh - have) / per_block - 1e-9))
        if need:
            purchases.append((float(start), need))
    return purchases


def compare_intervals(basis: EnergyBasis, required_mwh: float, life_years: int,
                      intervals: list[int], retention: Callable[[float], float],
                      discount: float) -> pd.DataFrame:
    """Total and discounted MWh bought for each augmentation interval (no price forecast)."""
    rows = []
    for k in intervals:
        try:
            buys = plan(basis, required_mwh, life_years, k, retention)
        except ValueError:
            continue
        mwh = np.array([n * basis.block_mwh for _, n in buys])
        year = np.array([y for y, _ in buys])
        rows.append({"interval_years": k, "initial_blocks": buys[0][1],
                     "initial_mwh": mwh[0], "total_mwh": mwh.sum(),
                     "discounted_mwh": float((mwh / (1 + discount) ** year).sum()),
                     "augmentations": len(buys) - 1})
    return pd.DataFrame(rows)
