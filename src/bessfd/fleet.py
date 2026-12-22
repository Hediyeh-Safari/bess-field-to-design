"""US battery plants from EIA forms 860 and 923 (as cleaned by Catalyst's PUDL)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_monthly(eia923: Path, generators: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_parquet(eia923, columns=["plant_id_eia", "report_date", "prime_mover_code",
                                         "fuel_consumed_units", "gross_generation_mwh",
                                         "data_maturity"])
    m = m[m["prime_mover_code"] == "BA"].rename(
        columns={"fuel_consumed_units": "charge_mwh", "gross_generation_mwh": "discharge_mwh"})
    m["report_date"] = pd.to_datetime(m["report_date"])
    g = pd.read_parquet(generators, columns=["plant_id_eia", "report_date", "plant_name_eia", "state",
                                             "technology_description", "operational_status",
                                             "capacity_mw", "energy_storage_capacity_mwh",
                                             "generator_operating_date"])
    g = g[(g["technology_description"] == "Batteries") & (g["operational_status"] == "existing")].copy()
    g["year"] = pd.to_datetime(g["report_date"]).dt.year
    g["generator_operating_date"] = pd.to_datetime(g["generator_operating_date"])
    plants = (g.groupby(["plant_id_eia", "year"])
              .agg(name=("plant_name_eia", "first"), state=("state", "first"),
                   mw=("capacity_mw", "sum"),
                   mwh=("energy_storage_capacity_mwh", lambda x: x.sum(min_count=len(x))),
                   online=("generator_operating_date", "max"))
              .reset_index())
    return m, plants


def yearly(monthly: pd.DataFrame, plants: pd.DataFrame, year: int, *, min_mw: float,
           rte_range: tuple[float, float], max_cycles: float) -> tuple[pd.DataFrame, dict]:
    """Plants with 12 reported months in a full operating year, with implausible rows removed."""
    m = monthly[monthly["report_date"].dt.year == year]
    a = (m.groupby("plant_id_eia").agg(months=("report_date", "nunique"), charge=("charge_mwh", "sum"),
                                       discharge=("discharge_mwh", "sum")).reset_index())
    a = a.merge(plants[plants["year"] == year], on="plant_id_eia")
    full = a[(a["months"] == 12) & (a["mw"] >= min_mw) & (a["online"].dt.year < year)
             & (a["charge"] > 0)].copy()
    full["rte"] = full["discharge"] / full["charge"]
    full["cycles"] = full["discharge"] / full["mwh"]
    ok = full["rte"].between(*rte_range) & (full["cycles"].isna() | (full["cycles"] <= max_cycles))
    return full[ok].reset_index(drop=True), {"eligible": len(full), "removed": int((~ok).sum())}


def plant_monthly(monthly: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    m = monthly[monthly["plant_id_eia"].isin(ids) & (monthly["charge_mwh"] > 0)].copy()
    m["rte"] = m["discharge_mwh"] / m["charge_mwh"]
    return m.sort_values(["plant_id_eia", "report_date"])
