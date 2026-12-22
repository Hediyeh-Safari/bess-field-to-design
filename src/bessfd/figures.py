"""All figures, drawn only from the files in results/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f1f6fd", "#8fbcf0", BLUE, "#0d3f7a"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": PALE, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titlelocation": "left",
    "figure.dpi": 160, "legend.frameon": False, "lines.linewidth": 2,
})


def _finish(fig, path: Path, title: str, source: str) -> None:
    fig.suptitle(title, x=0.01, y=0.985, ha="left", va="top", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.012, source, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.945))
    fig.savefig(path)
    plt.close(fig)


def validation(res: Path, out: Path, cfg: dict) -> None:
    d = pd.read_csv(res / "validation_energy.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), sharey=True)
    for ax, (rate, x) in zip(axes, d.groupby("rate", sort=False)):
        k = np.arange(len(x))
        ax.bar(k - 0.19, x["published"], 0.36, color=PALE, label="Published by PNNL")
        ax.bar(k + 0.19, x["computed"], 0.36, color=BLUE, label="Computed here")
        for i, (a, b) in enumerate(zip(x["published"], x["computed"])):
            ax.text(i - 0.19, a + 0.008, f"{a:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.19, b + 0.008, f"{b:.2f}", ha="center", fontsize=8)
        ax.set_xticks(k, [p.replace("after ", "after\n") for p in x["phase"]])
        ax.set_title(f"Discharge at {rate}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Energy delivered / rated energy")
    axes[0].set_ylim(0, 0.95)
    axes[0].legend(loc="upper left", ncols=1, fontsize=8)
    _finish(fig, out / "1_validation.png", f"{(d['difference'].abs() <= 0.02).sum()} of {len(d)} published capacity tests are matched within 0.02",
            "Data: PSE Glacier 2 MW / 4.4 MWh (Zenodo 22947521). Published: PNNL-29378, Table 2.5.")


def capacity(res: Path, out: Path, cfg: dict) -> None:
    d = pd.read_csv(res / "capacity_monthly.csv")
    f = json.loads((res / "field.json").read_text())
    d["capacity"] = d["median"] * f["strings"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for _, x in d.groupby("string"):
        ax.plot(x["day"], x["capacity"], color=PALE, lw=0.8)
    m = d.groupby("day")["capacity"].median()
    ax.plot(m.index, m, color=BLUE, lw=2.4)
    ax.annotate("Fleet median", (m.index[-3], m.iloc[-3]), xytext=(-8, 34),
                textcoords="offset points", fontsize=9, ha="right",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7})
    ax.set(xlabel="Day of record", ylabel="Usable AC capacity / rated energy", ylim=(0.7, 1.08))
    rates = [-100 * v for v in (f["fade_per_year"]["median"], *f["fade_by_min_depth"].values())]
    _finish(fig, out / "2_capacity.png",
            f"Capacity falls {min(rates):.1f} to {max(rates):.1f}% per year, depending on the depth filter",
            "Grey: each of 34 strings, monthly median; a few months fall below the axis. "
            "Data: EPRI_LFP1 (Zenodo 22947521).")


def reliability(res: Path, out: Path, cfg: dict) -> None:
    s = pd.read_csv(res / "strings.csv").sort_values("availability", ascending=False)
    p = pd.read_csv(res / "outage_pareto.csv").iloc[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
    k = np.arange(len(s))
    a.hlines(k, s["availability"] * 100, 100, color=PALE, lw=2)
    a.plot(s["availability"] * 100, k, "o", color=BLUE, ms=5)
    a.set_yticks(k, s["string"], fontsize=6.5)
    a.set(xlim=(87, 100.2), ylim=(-1, len(s)), xlabel="Availability while dispatched (%)",
          title="Availability of each string")
    a.grid(axis="y", visible=False)
    b.barh(p["evidence"], p["share"] * 100, color=BLUE, height=0.6)
    for i, (v, n) in enumerate(zip(p["share"], p["events"])):
        b.text(v * 100 + 0.8, i, f"{v:.0%}  ({n} outages)", va="center", fontsize=8.5)
    b.set(xlim=(0, p["share"].max() * 100 * 1.45), xlabel="Share of lost energy (%)",
          title="Lost energy by what the data show")
    b.grid(axis="y", visible=False)
    _finish(fig, out / "3_availability.png",
            f"A few strings cause most downtime (mean availability {s['availability'].mean():.1%})",
            "Evidence categories, not confirmed root causes: no public alarm log exists. Data: EPRI_LFP1.")


def outage_map(res: Path, out: Path, cfg: dict) -> None:
    h = pd.read_csv(res / "offline_by_month.csv").set_index("string").dropna(axis=1, how="all") * 100
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.grid(False)
    im = ax.pcolormesh(np.arange(h.shape[1] + 1), np.arange(h.shape[0] + 1), h, cmap=SEQUENTIAL,
                       vmin=0, vmax=60, edgecolors="white", linewidth=0.8)
    ax.set_yticks(np.arange(len(h)) + 0.5, h.index, fontsize=6.5)
    ax.set_xticks(np.arange(h.shape[1]) + 0.5, h.columns, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="30-day period of the record", ylabel="String (block-number)")
    fig.colorbar(im, ax=ax, label="Offline while dispatched (%)", extend="max", pad=0.02)
    _finish(fig, out / "4_outage_map.png", "When and where strings were offline",
            "White: too little dispatch to judge. Data: EPRI_LFP1 (Zenodo 22947521).")


def cell(res: Path, out: Path, cfg: dict) -> None:
    t = pd.read_csv(res / "cell_trace.csv")
    r, c = t["rack"].iloc[0], t["cell"].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    tail = t[t["minute"] >= t["minute"].max() * 0.85]
    for ax, x, title in ((a, t, "Whole discharge"), (b, tail, "Last 15%")):
        ax.fill_between(x["minute"], x["min_v"], x["max_v"], color=GRID, lw=0, label="Other 395 cells")
        ax.plot(x["minute"], x["median_v"], color=MUTED, lw=1.3, label="Median")
        ax.plot(x["minute"], x["cell_v"], color=ORANGE, label=f"Cell {c}")
        ax.set(xlabel="Minutes", title=title)
    a.set_ylabel("Cell voltage (V)")
    a.legend(loc="lower left", fontsize=8.5)
    _finish(fig, out / "5_weak_cell.png", f"Rack {r}, cell {c} drops early at the end of discharge",
            "The same cell is flagged again seven months later. Data: Qu 2026 (Zenodo 20094787), October 2024.")


def fleet(res: Path, out: Path, cfg: dict) -> None:
    y = pd.read_csv(res / "fleet_plants.csv")
    f = json.loads((res / "field.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4))
    n, *_ = ax.hist(y["rte"] * 100, bins=np.arange(50, 101, 2), color=BLUE, edgecolor="white", lw=1.5)
    own = y[y["plant_id_eia"].isin(cfg["fleet"]["intersect_plants"])]
    lines = [(y["rte"].median(), "US median", INK, "--", "right"),
             (f["site_rte"], "EPRI_LFP1, no auxiliaries", GREEN, "-", "right"),
             (own["rte"].mean(), "Intersect: Oberon I and II", ORANGE, "-", "left")]
    for i, (v, label, color, style, side) in enumerate(lines):
        top = n.max() * (1.32 - 0.13 * i)
        ax.vlines(v * 100, 0, top, color=color, ls=style, lw=1.8)
        ax.text(v * 100 + (0.5 if side == "left" else -0.5), top, f"{label}: {v:.1%}", va="top",
                ha=side, fontsize=8.8)
    ax.set(xlabel="Round-trip efficiency, yearly discharge / charge (%)", ylabel="Plants",
           ylim=(0, n.max() * 1.36))
    _finish(fig, out / "6_us_fleet.png",
            f"Round-trip efficiency of {len(y)} US battery plants in {cfg['fleet']['year']}",
            "Plants of at least 20 MW with a full year of data. Data: EIA-860 and EIA-923 through PUDL v2026.12.0.")


def design(res: Path, out: Path, cfg: dict) -> None:
    r, e = pd.read_csv(res / "retention.csv"), pd.read_csv(res / "poi_energy.csv")
    d = json.loads((res / "design.json").read_text())
    need = cfg["design"]["poi_mw"] * cfg["design"]["duration_h"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    style = {"lab model": GREEN, "field-scaled": BLUE}
    names = {"lab model": "Lab model", "field-scaled": "Scaled to field"}
    for k, color in style.items():
        a.plot(r["year"], r[k] * 100, color=color)
        a.text(20.3, r[k].iloc[-1] * 100, names[k], va="center", fontsize=9)
        x = e[e["case"] == k]
        year = x["year"] + (x["when"] == "end")
        b.plot(year, x["poi_mwh"], color=color, label=f"{names[k]}: buy {d['initial_mwh'][k]:.0f} MWh, "
                                                      f"{d['total_mwh'][k]:.0f} in total")
    a.axvspan(0, d["lab_conditions"]["window_years"], color=GRID, lw=0)
    a.text(0.2, 43, "measured\nspan", fontsize=8, color=MUTED)
    a.set(xlabel="Year", ylabel="Capacity left (%)", ylim=(40, 101), xlim=(0, 26),
          title="Capacity of one purchase")
    a.set_xticks(range(0, 21, 5))
    b.axhline(need, color=INK, ls="--", lw=1.2)
    b.text(20, need - 3, f"Required: {need} MWh", ha="right", va="top", fontsize=9)
    b.set(xlabel="Year", ylabel="Energy at the POI (MWh)", title="Energy with top-ups every 5 years",
          ylim=(need - 25, e["poi_mwh"].max() + 30))
    b.set_xticks(range(0, 21, 5))
    b.legend(loc="upper right", fontsize=8.5)
    _finish(fig, out / "7_energy_plan.png", "Field ageing raises the energy to buy for a 100 MW / 400 MWh plant",
            "Beyond the measured span both curves are extrapolations. Lab model: NREL BLAST-Lite LFP 250 Ah.")


def one_line(res: Path, out: Path, cfg: dict) -> None:
    c = pd.read_csv(res / "cable_schedule.csv")
    d = json.loads((res / "design.json").read_text())
    m = cfg["design"]["mv"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.axis("off")
    sizes = sorted(c["area_mm2"].unique())
    widths = dict(zip(sizes, np.linspace(1.4, 6, len(sizes))))
    names = c.drop_duplicates("area_mm2").set_index("area_mm2")["cable"]
    nf = c["feeder"].max()
    ax.plot([0, 0], [0.5, nf + 0.5], color=INK, lw=4, solid_capstyle="butt")
    mid = (nf + 1) / 2
    ax.plot([-2.1, 0], [mid, mid], color=INK, lw=1.8)
    for x in (-1.15, -0.95):
        ax.add_patch(plt.matplotlib.patches.Ellipse((x, mid), 0.3, 0.42, fill=False, ec=INK, lw=1.8, zorder=3))
    ax.text(-2.1, mid + 0.12, f"POI {m['kv_poi']} kV", fontsize=9)
    ax.text(-1.05, mid - 0.32, f"{m['mpt_mva']} MVA\nZ {m['mpt_z']:.1%}", ha="center", va="top", fontsize=8.5)
    ax.text(0, nf + 0.62, f"{m['kv_mv']} kV bus, {d['fault']['total_ka']:.1f} kA", ha="center", fontsize=9)
    for f, x in c.groupby("feeder"):
        y, left = nf + 1 - f, 0.0
        for g in x.itertuples():
            right = left + (1.6 if g.segment == 0 else 1.0)
            ax.plot([left, right], [y, y], color=BLUE, lw=widths[g.area_mm2], solid_capstyle="butt")
            left = right
            ax.plot(left, y, "s", color="white", mec=INK, mew=1.4, ms=11, zorder=3)
        ax.text(0.12, y + 0.17, f"Feeder {f}: {x['amps'].max():.0f} A, {1000 * x['km'].iloc[0]:.0f} m",
                fontsize=8.2)
    for i, s in enumerate(sizes):
        ax.plot([0.2 + 2 * i, 0.7 + 2 * i], [-0.15, -0.15], color=BLUE, lw=widths[s], solid_capstyle="butt")
        ax.text(0.8 + 2 * i, -0.15, names[s], va="center", fontsize=8.5)
    ax.set(xlim=(-2.3, 7.6), ylim=(-0.4, nf + 0.95))
    _finish(fig, out / "8_one_line.png",
            f"Collector design: {d['stations']} stations of {m['station_mva']} MVA on {nf} feeders",
            "Each square is one PCS and transformer station. Equipment data are typical values, not a vendor's.")


def make_all(results: Path, out: Path, cfg: dict) -> None:
    out.mkdir(exist_ok=True)
    for draw in (validation, capacity, reliability, outage_map, cell, fleet, design, one_line):
        draw(results, out, cfg)
