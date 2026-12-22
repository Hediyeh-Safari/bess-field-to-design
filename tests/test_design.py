"""Design calculations against independent references."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bessfd import degradation, mv, sizing

CFG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())["design"]


# Reference numbers: the original BLAST-Lite 1.1.3 class stepped day by day.
@pytest.mark.parametrize("temp,dod,rate,efc,days,expected", [
    (25, 0.9, 0.25, 1.00, 365, 0.030826963527),
    (25, 0.9, 0.25, 1.00, 3653, 0.172420462490),
    (35, 0.8, 0.20, 0.75, 365, 0.030555595585),
    (35, 0.8, 0.20, 0.75, 3653, 0.141050470212),
])
def test_lab_model_matches_blast_lite(temp, dod, rate, efc, days, expected):
    loss = degradation.lab_loss(np.array(days / 365.25), temp_c=temp, soc_samples=np.linspace(0, 1, 101),
                                efc_per_day=efc, dod=dod, c_rate=rate)
    assert loss == pytest.approx(expected, rel=0.005)


@pytest.fixture(scope="module")
def plant():
    m = CFG["mv"]
    base = mv.Plant(poi_mw=100, poi_pf=0.95, stations=0,
                    **{k: tuple(v) if isinstance(v, list) else v for k, v in m.items() if k != "v_min_pu"})
    return mv.choose_stations(base, pd.DataFrame(CFG["cables"]), 0.95, 100, 32.868)


def test_load_flow_and_fault_match_pandapower(plant):
    p, segments, flow, _ = plant
    other = mv.pandapower_check(p, segments, flow["p_station"], flow["q_station"])
    assert flow["p_poi"] == pytest.approx(100, abs=1e-6)
    assert flow["p_poi"] == pytest.approx(other["p_poi"], rel=1e-3)
    assert flow["loss_mw"] == pytest.approx(other["loss_mw"], rel=0.01)
    assert flow["v_max"] == pytest.approx(other["v_max"], abs=1e-4)
    assert mv.fault_current_ka(p)["grid_ka"] == pytest.approx(other["grid_ka"], rel=1e-4)


def test_one_station_can_fail(plant):
    p, _, flow, one_out = plant
    assert flow["station_loading"] < one_out["station_loading"] <= 1
    assert p.stations == sum(p.stations_per_feeder())


def test_plan_always_holds_the_requirement():
    basis = sizing.EnergyBasis(5, 0.84, 0.9875, 0.0037, 4)

    def retention(y):
        return 1 - 0.05 * y**0.7

    for interval in (2, 5, 20):
        buys = sizing.plan(basis, 400, 20, interval, retention)
        for y in range(20):
            assert sizing.fleet_energy(basis, buys, y + 1 - 1e-9, retention) >= 400 - 1e-3
