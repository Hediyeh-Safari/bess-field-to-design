"""Medium-voltage collector design: cables, load flow, reactive power and fault level.

The load flow here is a backward/forward sweep written from circuit equations.
``pandapower_check`` builds the same plant in pandapower (Newton-Raphson, IEC 60909),
so the two results are independent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

RHO_AL_20C = 0.028264   # ohm mm2/m
ALPHA_AL = 0.00403      # 1/K
K_AL_XLPE = 94.0        # A s^0.5 / mm2, aluminium, XLPE, 90 to 250 degC


@dataclass(frozen=True)
class Plant:
    poi_mw: float
    poi_pf: float
    kv_poi: float
    kv_mv: float
    kv_lv: float
    freq_hz: float
    grid_sc_mva: float
    grid_x_r: float
    mpt_mva: float
    mpt_z: float
    mpt_x_r: float
    mpt_no_load_kw: float
    station_mva: float
    station_z: float
    station_x_r: float
    station_no_load_kw: float
    stations: int
    feeders: int
    spacing_m: float
    home_run_m: tuple[float, ...]
    derating: float
    fault_clear_s: float

    def stations_per_feeder(self) -> list[int]:
        q, r = divmod(self.stations, self.feeders)
        return [q + (i < r) for i in range(self.feeders)]


def cable_r(area_mm2: float, temp_c: float = 90.0, ac_factor: float = 1.02) -> float:
    """AC resistance in ohm/km."""
    return RHO_AL_20C * (1 + ALPHA_AL * (temp_c - 20)) / area_mm2 * 1000 * ac_factor


def split_z(z: float, x_r: float) -> complex:
    r = z / np.hypot(1, x_r)
    return complex(r, r * x_r)


def fault_current_ka(p: Plant) -> dict:
    """Three-phase fault at the 34.5 kV bus: grid by IEC 60909, inverters added at 1.2 pu."""
    c = 1.1
    zq = c * p.kv_poi**2 / p.grid_sc_mva * (p.kv_mv / p.kv_poi) ** 2
    z_grid = split_z(zq, p.grid_x_r)
    z_t = split_z(p.mpt_z, p.mpt_x_r)
    k_t = 0.95 * c / (1 + 0.6 * z_t.imag)
    z_total = z_grid + k_t * z_t * p.kv_mv**2 / p.mpt_mva
    grid = c * p.kv_mv / (np.sqrt(3) * abs(z_total))
    inverters = 1.2 * p.stations * p.station_mva / (np.sqrt(3) * p.kv_mv)
    total = grid + inverters
    return {"grid_ka": grid, "inverter_ka": inverters, "total_ka": total,
            "min_area_mm2": total * 1000 * np.sqrt(p.fault_clear_s) / K_AL_XLPE}


def select_cables(p: Plant, cables: pd.DataFrame, v_min_pu: float) -> list[list[dict]]:
    """Smallest cable per segment that carries the load and survives the fault."""
    i_station = p.station_mva * 1000 / (np.sqrt(3) * p.kv_mv * v_min_pu)
    area_fault = fault_current_ka(p)["min_area_mm2"]
    out = []
    for f, n in enumerate(p.stations_per_feeder()):
        segments = []
        for s in range(n):  # segment s carries stations s..n-1; segment 0 is the home run
            amps = (n - s) * i_station
            ok = cables[(cables["ampacity_a"] * p.derating >= amps)
                        & (cables["area_mm2"] >= area_fault)]
            if ok.empty:
                raise ValueError(f"no cable carries {amps:.0f} A on feeder {f + 1}")
            c = ok.iloc[0]
            segments.append({"feeder": f + 1, "segment": s, "amps": amps, "cable": c["name"],
                             "area_mm2": c["area_mm2"], "loading": amps / (c["ampacity_a"] * p.derating),
                             "km": (p.home_run_m[f] if s == 0 else p.spacing_m) / 1000,
                             "r": cable_r(c["area_mm2"]), "x": c["x_ohm_km"],
                             "c_uf": c["c_uf_km"]})
        out.append(segments)
    return out


def load_flow(p: Plant, segments: list[list[dict]], p_station: float, q_station: float,
              tol: float = 1e-10, max_iter: int = 200) -> dict:
    """Backward/forward sweep in per unit (base = main transformer MVA)."""
    base = p.mpt_mva
    zb = p.kv_mv**2 / base
    w = 2 * np.pi * p.freq_hz
    z_st = split_z(p.station_z, p.station_x_r) * base / p.station_mva
    y_st = p.station_no_load_kw / 1000 / base
    z_mpt = split_z(p.mpt_z, p.mpt_x_r)
    y_mpt = p.mpt_no_load_kw / 1000 / base
    s_lv = complex(p_station, q_station) / base
    zs = [[complex(g["r"], g["x"]) * g["km"] / zb for g in f] for f in segments]
    ys = [[1j * w * g["c_uf"] * 1e-6 * g["km"] * zb for g in f] for f in segments]

    v_bus = 1 + 0j
    v = [np.ones(len(f), complex) for f in segments]
    v_lv = [np.ones(len(f), complex) for f in segments]
    for _ in range(max_iter):
        i_bus = 0j
        feeder_i = []
        for f, z in enumerate(zs):
            i_down = 0j
            i_seg = np.zeros(len(z), complex)
            for s in range(len(z) - 1, -1, -1):
                i_inj = np.conj(s_lv / v_lv[f][s]) - y_st * v[f][s]
                i_down = i_down + i_inj - v[f][s] * ys[f][s] / 2
                i_seg[s] = i_down
                up = v_bus if s == 0 else v[f][s - 1]
                i_down = i_down - up * ys[f][s] / 2
            feeder_i.append(i_seg)
            i_bus += i_down
        # Slack at the POI. Magnetising loss of the main transformer sits on its HV side.
        new_bus = 1 + i_bus * z_mpt
        err = abs(new_bus - v_bus)
        v_bus = new_bus
        for f, z in enumerate(zs):
            up = v_bus
            for s in range(len(z)):
                v[f][s] = up + feeder_i[f][s] * z[s]
                up = v[f][s]
                nv = v[f][s] + np.conj(s_lv / v_lv[f][s]) * z_st
                err = max(err, abs(nv - v_lv[f][s]))
                v_lv[f][s] = nv
        if err < tol:
            break
    else:
        raise RuntimeError("load flow did not converge")
    s_poi = (np.conj(i_bus) - y_mpt) * base
    gen = p.stations * p_station
    all_v = np.abs(np.concatenate(v))
    return {"p_poi": s_poi.real, "q_poi": s_poi.imag, "loss_mw": gen - s_poi.real,
            "efficiency": s_poi.real / gen, "v_bus": abs(v_bus),
            "v_max": float(all_v.max()), "v_min": float(all_v.min()),
            "v_lv_max": float(np.abs(np.concatenate(v_lv)).max())}


def solve_for_poi(p: Plant, segments: list[list[dict]], p_poi: float, q_poi: float) -> dict:
    """Station P and Q that give the requested flow at the POI (fixed-point correction)."""
    ps, qs = p_poi / p.stations, q_poi / p.stations
    for _ in range(100):
        r = load_flow(p, segments, ps, qs)
        dp, dq = p_poi - r["p_poi"], q_poi - r["q_poi"]
        ps, qs = ps + dp / p.stations, qs + dq / p.stations
        if max(abs(dp), abs(dq)) < 1e-7:
            break
    else:
        raise RuntimeError("could not reach the requested POI flow")
    s = float(np.hypot(ps, qs))
    return r | {"p_station": ps, "q_station": qs, "s_station": s, "station_loading": s / p.station_mva}


def choose_stations(p: Plant, cables: pd.DataFrame, v_min_pu: float, p_poi: float, q_poi: float,
                    ) -> tuple[Plant, list[list[dict]], dict, dict]:
    """Fewest PCS stations that still deliver full POI power with one station out."""
    n = int(np.ceil(p_poi / p.station_mva))
    while True:
        trial = replace(p, stations=n)
        segments = select_cables(trial, cables, v_min_pu)
        outage = replace(p, stations=n - 1)
        # the first feeder is the longest; it loses its last station
        one_out = solve_for_poi(outage, [segments[0][:-1], *segments[1:]], p_poi, q_poi)
        if one_out["station_loading"] <= 1:
            return trial, segments, solve_for_poi(trial, segments, p_poi, q_poi), one_out
        n += 1


def pandapower_check(p: Plant, segments: list[list[dict]], p_station: float, q_station: float) -> dict:
    """Same plant, solved by pandapower."""
    import pandapower as pp
    import pandapower.shortcircuit as sc

    net = pp.create_empty_network(f_hz=p.freq_hz, sn_mva=p.mpt_mva)
    hv = pp.create_bus(net, p.kv_poi)
    mv = pp.create_bus(net, p.kv_mv)
    pp.create_ext_grid(net, hv, s_sc_max_mva=p.grid_sc_mva, rx_max=1 / p.grid_x_r)

    def trafo(h, l, mva, vh, vl, z, x_r, kw):
        pp.create_transformer_from_parameters(
            net, h, l, sn_mva=mva, vn_hv_kv=vh, vn_lv_kv=vl, vk_percent=100 * z,
            vkr_percent=100 * split_z(z, x_r).real, pfe_kw=kw, i0_percent=100 * kw / 1000 / mva,
            shift_degree=0, tap_side=None)

    trafo(hv, mv, p.mpt_mva, p.kv_poi, p.kv_mv, p.mpt_z, p.mpt_x_r, p.mpt_no_load_kw)
    for feeder in segments:
        up = mv
        for g in feeder:
            b = pp.create_bus(net, p.kv_mv)
            pp.create_line_from_parameters(net, up, b, g["km"], g["r"], g["x"], g["c_uf"] * 1000, 1.0)
            lv = pp.create_bus(net, p.kv_lv)
            trafo(b, lv, p.station_mva, p.kv_mv, p.kv_lv, p.station_z, p.station_x_r,
                  p.station_no_load_kw)
            pp.create_sgen(net, lv, p_station, q_station)
            up = b
    pp.runpp(net, tolerance_mva=1e-9, trafo_model="pi", numba=False)
    p_poi, q_poi = -net.res_ext_grid.p_mw.iloc[0], -net.res_ext_grid.q_mvar.iloc[0]
    v = net.res_bus.vm_pu[net.bus.vn_kv == p.kv_mv]
    net.sgen.drop(net.sgen.index, inplace=True)
    sc.calc_sc(net, case="max", bus=mv)
    return {"p_poi": p_poi, "q_poi": q_poi, "loss_mw": p.stations * p_station - p_poi,
            "v_max": v.max(), "grid_ka": net.res_bus_sc.ikss_ka.loc[mv]}
