from pathlib import Path

import pandas as pd
import pytest
import yaml

from bessfd import fleet, validate

ROOT = Path(__file__).parents[1]
DATA = Path(__file__).parent / "data"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def test_published_c22_baseline_energy():
    cyc = validate.capacity_cycles(pd.read_parquet(DATA / "pse_c22.parquet"), CFG["validation"])
    energy = cyc.loc[(cyc["rate"] == "C/2.2") & (cyc["kind"] == 1), "energy"]
    assert len(energy) >= 3
    published = validate.PUBLISHED_ENERGY["baseline", "C/2.2"]
    assert energy.median() == pytest.approx(published, abs=0.015)


def test_oberon_yearly_efficiency():
    raw = pd.read_parquet(DATA / "eia923_oberon_2025.parquet")
    raw = raw.rename(columns={"fuel_consumed_units": "charge_mwh", "gross_generation_mwh": "discharge_mwh"})
    m = fleet.plant_monthly(raw, [65734, 65735])
    y = m.groupby("plant_id_eia")[["charge_mwh", "discharge_mwh"]].sum()
    assert len(m) == 24
    assert (y["discharge_mwh"] / y["charge_mwh"]).between(0.89, 0.92).all()
