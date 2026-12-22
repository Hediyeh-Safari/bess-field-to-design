"""KPI and outage logic on real excerpts (see tests/data/README.md)."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bessfd import kpi, rca

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def field():
    d = pl.read_parquet(DATA / "lfp1_blocks_1427_1428.parquet")

    def wide(v):
        return d.pivot(on="Meter", index="HoursElapsed", values=v).sort("HoursElapsed")

    p = wide("Power")
    names = p.columns[1:]
    return {"t": p["HoursElapsed"].to_numpy(), "names": [n[3:] for n in names],
            **{v: wide(v).select(names).to_numpy() for v in ("Power", "RequestedPower", "SOC", "TempMax")}}


@pytest.fixture(scope="module")
def state(field):
    # Four of the six strings in the excerpt trip together, so the plant's use is judged
    # from block 1428, which stayed in service.
    ref = [i for i, n in enumerate(field["names"]) if n.startswith("1428")]
    one = [kpi.string_state(field["Power"][:, [*ref, *ref, i]], field["SOC"][:, [*ref, *ref, i]],
                            p_min=0.002, p_zero=2e-4, soc_empty=0.03, soc_full=0.97)[:, -1]
           for i in range(len(field["names"]))]
    return np.column_stack(one)


def test_whole_block_trip_is_found(field, state):
    a = dict(zip(field["names"], kpi.availability(state)))
    assert all(a[f"1427-{k}"] < 0.6 for k in range(1, 5))
    assert all(a[f"1428-{k}"] > 0.95 for k in (1, 2))


def test_trip_is_grouped_and_classified(field, state):
    ev = rca.outage_events(field["t"], state, field["Power"], field["RequestedPower"], field["SOC"],
                           field["TempMax"], field["names"], min_samples=3, lookback=12,
                           target_zero=2e-4, temp_valid=(-20, 75))
    ev = rca.common_cause(ev, 0.17, 3)
    ev["evidence"] = rca.evidence_category(ev, hot_excess_c=8, soc_edge=0.05)
    longest = ev.nlargest(4, "samples")
    assert set(longest["string"]) == {"1427-1", "1427-2", "1427-3", "1427-4"}
    assert longest["group"].nunique() == 1
    assert set(longest["evidence"]) == {"one block together"}
    assert rca.pareto(ev)["events"].sum() == len(ev)


def test_string_capacity_is_near_one_share_of_rated(field):
    cap = kpi.string_capacity(field["t"], field["Power"], field["SOC"], field["names"],
                              p_min=2e-4, min_dsoc=0.5, max_gap_h=0.1)
    in_service = cap[cap["string"].str.startswith("1428")]
    assert len(in_service) == 4
    assert (in_service["capacity"] * 34).median() == pytest.approx(0.87, abs=0.08)


def test_theil_sen_ignores_an_outlier():
    x = np.arange(10.0)
    y = 1 - 0.05 * x
    y[4] = 9
    assert kpi.theil_sen(x, y) == pytest.approx(-0.05)
