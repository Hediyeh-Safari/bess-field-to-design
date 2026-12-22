"""Run the study: python -m bessfd.pipeline [download|validate|field|cells|fleet|design|figures|all]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import cells, data, degradation, fleet, kpi, mv, rca, review, sizing, validate
from .segments import step_hours

ROOT = Path(__file__).resolve().parents[2]


class Study:
    def __init__(self, config: Path):
        self.cfg = yaml.safe_load(config.read_text())
        self.raw = ROOT / self.cfg["data_dir"]
        self.out = ROOT / "results"
        self.out.mkdir(exist_ok=True)

    def csv(self, name: str, table: pd.DataFrame, digits: int = 5) -> None:
        table.round(digits).to_csv(self.out / f"{name}.csv", index=False)

    def dump(self, name: str, content: dict) -> None:
        text = json.dumps(content, indent=2, default=lambda o: o.item())
        (self.out / f"{name}.json").write_text(text + "\n")

    def load(self, name: str) -> dict:
        return json.loads((self.out / f"{name}.json").read_text())

    # ------------------------------------------------------------------ stages
    def download(self) -> None:
        data.download(self.raw)

    def validate(self) -> None:
        """Can the method reproduce numbers that PNNL published for the same battery?"""
        cfg = self.cfg["validation"]
        d = data.load_pse(self.raw / "PSE.feather")
        cyc = validate.capacity_cycles(d, cfg)
        energy, rte = validate.compare(cyc)
        self.csv("validation_energy", energy)
        self.csv("validation_rte", rte)
        self.dump("validation", {
            "largest_difference": energy.loc[energy["difference"].abs().idxmax()].to_dict(),
            "median_abs_difference": energy["difference"].abs().median(),
            "step_response": validate.step_response(d, **cfg["step"])})

    def field(self) -> None:
        """Availability, capacity, efficiency, outages and guarantee margin of 34 strings."""
        c, o = self.cfg["field"], self.cfg["field"]["outage"]
        d = data.load_strings(self.raw / "EPRI_LFP1.feather")
        t, names, power, soc = d["t"], d["names"], d["power"], d["soc"]
        gap = c["max_gap_h"]

        state = kpi.string_state(power, soc, p_min=c["p_dispatch"], p_zero=c["p_zero"],
                                 soc_empty=c["soc_empty"], soc_full=c["soc_full"])
        cap = kpi.string_capacity(t, power, soc, names, p_min=c["p_zero"],
                                  min_dsoc=c["min_dsoc"], max_gap_h=gap)
        per, fade = kpi.fade_per_year(cap, bin_days=c["trend_bin_days"],
                                      min_per_bin=c["trend_min_per_bin"], seed=c["seed"],
                                      n_boot=c["bootstrap"])
        ev = rca.outage_events(t, state, power, d["target"], soc, d["temp"], names,
                               min_samples=o["min_samples"], lookback=o["lookback"],
                               target_zero=c["p_zero"], temp_valid=tuple(o["temp_valid_c"]))
        ev = rca.common_cause(ev, o["together_h"], o["outlast_factor"])
        ev["evidence"] = rca.evidence_category(ev, hot_excess_c=o["hot_excess_c"],
                                               soc_edge=o["soc_edge"])

        # does the fade rate depend on how deep a discharge must be to count?
        sensitivity = {}
        for depth in c["fade_check_depths"]:
            _, x = kpi.fade_per_year(cap[cap["soc0"] - cap["soc1"] >= depth],
                                     bin_days=c["trend_bin_days"], min_per_bin=c["trend_min_per_bin"],
                                     seed=c["seed"], n_boot=c["bootstrap"])
            sensitivity[f"{depth:g}"] = x["median"]

        dt = step_hours(t, gap)[:, None]
        seen = np.isfinite(power)
        days = (dt * seen).sum(axis=0) / 24
        out = np.nansum(np.clip(power, 0, None) * dt, axis=0)
        strings = pd.DataFrame({
            "string": names, "availability": kpi.availability(state),
            "outages": ev["string"].value_counts().reindex(names, fill_value=0).to_numpy(),
            "lost_energy": ev.groupby("string")["lost_energy"].sum().reindex(names, fill_value=0)
                             .to_numpy(),
            "energy_out": out, "days_observed": days}).merge(per, on="string", how="left")
        strings["efc_per_day"] = strings["energy_out"] / strings["capacity_start"] / strings["days_observed"]
        g = self.cfg["guarantee"]
        allowed = (1 - g["retention"]) / g["years"]
        strings["guarantee_margin_per_year"] = strings["fade_rate_per_year"] + allowed
        strings["years_to_guarantee_floor"] = (1 - g["retention"]) / -strings["fade_rate_per_year"]
        self.csv("strings", strings.sort_values("availability"))
        self.csv("outages", ev.drop(columns="group").assign(start_day=ev["start_h"] / 24), 4)
        self.csv("outage_pareto", rca.pareto(ev))
        shared = ev[ev["group_strings"] >= 2].groupby("group").agg(
            start_day=("start_h", lambda x: x.iloc[0] / 24), strings=("string", "nunique"),
            blocks=("block", lambda x: " ".join(sorted(set(x)))), lost_energy=("lost_energy", "sum"))
        self.csv("shared_trips", shared.sort_values("lost_energy", ascending=False).reset_index(drop=True))

        month = (t // (24 * c["trend_bin_days"])).astype(int)
        offline, rows = {}, []
        for m in np.unique(month):
            k = month == m
            used = np.isin(state[k], (1, 2, 3)).sum(axis=0)
            offline[m] = np.where(used >= 100, (state[k] == 2).sum(axis=0) / np.maximum(used, 1), np.nan)
            rt = kpi.round_trip(t[k], d["site_power"][k], d["aux"][k], gap)
            if rt["energy_in"] > 5:
                rows.append({"day": (m + 0.5) * c["trend_bin_days"], **rt,
                             "aux_mean": np.nanmean(d["aux"][k]), "ambient_c": np.nanmean(d["ambient"][k])})
        monthly = pd.DataFrame(rows)
        self.csv("site_monthly", monthly)
        heat = pd.DataFrame(offline, index=names).rename_axis("string").reset_index()
        self.csv("offline_by_month", heat, 4)
        b = cap.assign(day=(cap["day"] // c["trend_bin_days"] + 0.5) * c["trend_bin_days"])
        trend = b.groupby(["string", "day"])["capacity"].agg(["median", "size"]).reset_index()
        self.csv("capacity_monthly", trend[trend["size"] >= c["trend_min_per_bin"]])

        resets = sum(len(kpi.soc_resets(t, power[:, i], soc[:, i], p_zero=c["p_zero"],
                                        min_jump=c["soc_reset_min"], max_gap_h=gap))
                     for i in range(len(names)))
        hours = ev["end_h"] - ev["start_h"]
        lo, hi = o["temp_valid_c"]
        temp = d["temp"][(d["temp"] > lo) & (d["temp"] < hi)]
        site = kpi.round_trip(t, d["site_power"], d["aux"], gap)
        hourly_aux = pd.Series(d["aux"]).groupby((t // 1).astype(int)).mean()
        dsoc = cap["soc0"] - cap["soc1"]
        p_out = power[power > c["p_dispatch"]]
        self.dump("field", {
            "strings": len(names), "days": (t[-1] - t[0]) / 24,
            "availability_mean": strings["availability"].mean(),
            "availability_worst": strings["availability"].min(),
            "outages": len(ev), "command_removed_share": ev["command_removed"].mean(),
            "outages_per_string_year": len(ev) / (days.sum() / 365.25),
            "outage_hours_median": hours.median(), "outage_hours_p90": hours.quantile(0.9),
            "fade_per_year": fade, "fade_by_min_depth": sensitivity,
            "strings_below_guarantee_line": int((strings["guarantee_margin_per_year"] < 0).sum()),
            "soc_resets": resets, "site_rte": site["rte"], "site_rte_with_aux": site["rte_with_aux"],
            "duty": {
                "capacity_start": strings["capacity_start"].median() * len(names),
                "discharge_depth_p90": dsoc.quantile(0.9), "discharge_depth_median": dsoc.median(),
                "window_years": strings["span_days"].median() / 365.25,
                "efc_per_day": strings["efc_per_day"].median(),
                "c_rate": float(np.nanmedian(p_out)) / strings["capacity_start"].median(),
                "temp_c": float(temp.mean()),
                "soc_quantiles": np.nanquantile(soc, np.linspace(0, 1, 101)).round(4).tolist(),
                "aux_per_mwh_p95": hourly_aux.quantile(0.95), "aux_per_mwh_mean": hourly_aux.mean()}})

    def cells(self) -> None:
        """Voltage screening of 3564 cells, repeated in two files seven months apart."""
        c = self.cfg["cells"]
        racks, flags = [], []
        for m in c["files"]:
            path = self.raw / f"{m}.mat"
            r, v = cells.analyse_file(path, c["step_s"], c["tail"])
            racks.append(r)
            flags.append(cells.classify_cells(v, c["threshold_v"]).assign(file=m))
        racks, flags = pd.concat(racks, ignore_index=True), pd.concat(flags, ignore_index=True)
        self.csv("rack_spread", racks)
        self.csv("cell_flags", flags)
        if flags.empty:
            return
        # traces of the most deviating flagged cell, for the figure
        worst = flags.loc[flags[["Charge", "Discharge"]].abs().max(axis=1).idxmax()]
        first = racks[(racks["file"] == c["files"][0]) & (racks["type"] == "Discharge")].iloc[0]
        trace = cells.rack_trace(self.raw / f"{c['files'][0]}.mat", first["operation"],
                                 int(worst["rack"]), int(worst["cell"]), c["step_s"])
        self.csv("cell_trace", trace)

    def fleet(self) -> None:
        """How the measured efficiency compares with every large US battery plant."""
        c = self.cfg["fleet"]
        monthly, plants = fleet.load_monthly(self.raw / "eia923_storage.parquet",
                                             self.raw / "eia_generators.parquet")
        y, count = fleet.yearly(monthly, plants, c["year"], min_mw=c["min_mw"],
                                rte_range=tuple(c["rte_range"]), max_cycles=c["max_cycles"])
        self.csv("fleet_plants", y.drop(columns="months").sort_values("mw", ascending=False), 4)
        own = fleet.plant_monthly(monthly, list(c["intersect_plants"]))
        own["name"] = own["plant_id_eia"].map(c["intersect_plants"])
        self.csv("intersect_monthly", own[["plant_id_eia", "name", "report_date", "charge_mwh",
                                           "discharge_mwh", "rte", "data_maturity"]], 4)
        q = y["rte"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
        self.dump("fleet", {"year": c["year"], "plants": len(y), **count, "total_mw": y["mw"].sum(),
                            "rte_quantiles": {f"{k:g}": v for k, v in q.items()},
                            "median_cycles": y["cycles"].median()})

    def design(self) -> None:
        """Size a plant from the field numbers, then check the electrical design."""
        c, f = self.cfg["design"], self.load("field")
        duty, m = f["duty"], c["mv"]
        years = np.arange(0, c["life_years"] + 1)

        def lab(y):
            return degradation.lab_loss(y, temp_c=duty["temp_c"],
                                        soc_samples=np.array(duty["soc_quantiles"]),
                                        efc_per_day=duty["efc_per_day"],
                                        dod=duty["discharge_depth_median"], c_rate=duty["c_rate"])

        span = duty["window_years"]
        scale = degradation.field_scale(-f["fade_per_year"]["median"], span, float(lab(span)))
        slowest = min(-v for v in f["fade_by_min_depth"].values())
        scale_low = degradation.field_scale(slowest, span, float(lab(span)))
        curves = {"lab model": lambda y: 1 - float(lab(y)),
                  "field-scaled": lambda y: 1 - scale * float(lab(y)),
                  "field-scaled, slowest estimate": lambda y: 1 - scale_low * float(lab(y))}
        self.csv("retention", pd.DataFrame({"year": years, **{k: [fn(y) for y in years]
                                                              for k, fn in curves.items()}}))

        cables = pd.DataFrame(c["cables"])
        required = c["poi_mw"] * c["duration_h"]
        q_poi = c["poi_mw"] * np.tan(np.arccos(c["poi_pf"]))
        base = mv.Plant(poi_mw=c["poi_mw"], poi_pf=c["poi_pf"], stations=0,
                        **{k: tuple(v) if isinstance(v, list) else v
                           for k, v in m.items() if k != "v_min_pu"})
        usable = duty["capacity_start"] * duty["discharge_depth_p90"] * f["availability_mean"]

        def electrical(installed_mwh: float):
            # auxiliaries are fed at the substation, so stations deliver POI power plus aux
            aux = installed_mwh * duty["aux_per_mwh_p95"]
            return mv.choose_stations(base, cables, m["v_min_pu"], c["poi_mw"] + aux, q_poi)

        tables, chosen = [], {}
        for name, retention in curves.items():
            installed = required
            for _ in range(20):
                plant, segments, flow, one_out = electrical(installed)
                basis = sizing.EnergyBasis(c["block_mwh"], usable, flow["efficiency"],
                                           duty["aux_per_mwh_p95"], c["duration_h"])
                table = sizing.compare_intervals(basis, required, c["life_years"], c["intervals"],
                                                 retention, c["discount"])
                best = table[table["interval_years"] == c["interval_years"]].iloc[0]
                if best["total_mwh"] == installed:
                    break
                installed = float(best["total_mwh"])  # auxiliaries of the final, largest fleet
            else:
                raise RuntimeError("energy and electrical sizing did not settle")
            tables.append(table.assign(case=name))
            buys = sizing.plan(basis, required, c["life_years"], c["interval_years"], retention)
            chosen[name] = (best, buys, basis, retention, plant, segments, flow, one_out)
        self.csv("augmentation_options", pd.concat(tables))

        energy = []
        for name, (_, buys, basis, retention, *_rest) in chosen.items():
            for y in range(c["life_years"]):
                for when, t in (("start", y), ("end", y + 1 - 1e-9)):
                    energy.append({"case": name, "year": y, "when": when,
                                   "poi_mwh": sizing.fleet_energy(basis, buys, t, retention)})
        energy = pd.DataFrame(energy)
        self.csv("poi_energy", energy, 3)

        best, buys, basis, _, plant, segments, flow, one_out = chosen["field-scaled"]
        fault = mv.fault_current_ka(plant)
        second = mv.pandapower_check(plant, segments, flow["p_station"], flow["q_station"])
        case = energy.loc[energy["case"] == "field-scaled", "poi_mwh"].tolist()
        checks = review.review(plant, segments, flow, one_out, second, fault, required, case)
        self.csv("design_review", checks)
        self.csv("cable_schedule", pd.DataFrame([g for x in segments for g in x]), 4)
        self.dump("design", {
            "field_over_lab": scale, "field_over_lab_slowest": scale_low, "usable_share_of_rated": usable,
            "lab_conditions": {k: v for k, v in duty.items() if k != "soc_quantiles"},
            "purchases": {k: [[y, n] for y, n in v[1]] for k, v in chosen.items()},
            "interval_years": c["interval_years"],
            "initial_mwh": {k: v[0]["initial_mwh"] for k, v in chosen.items()},
            "total_mwh": {k: v[0]["total_mwh"] for k, v in chosen.items()},
            "stations": plant.stations, "stations_per_feeder": plant.stations_per_feeder(),
            "flow": flow, "one_station_out": one_out, "fault": fault, "pandapower": second,
            "all_checks_pass": bool(checks["pass"].all())})

    def figures(self) -> None:
        from . import figures
        figures.make_all(self.out, ROOT / "figures", self.cfg)


STAGES = ["download", "validate", "field", "cells", "fleet", "design", "figures"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    a = parser.parse_args()
    study = Study(a.config)
    for name in STAGES if a.stage == "all" else [a.stage]:
        print(f"== {name}", flush=True)
        getattr(study, name)()


if __name__ == "__main__":
    main()
