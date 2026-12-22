"""Cell-level analysis of the in-service LFP cluster published by Qu (2026).

The files are MATLAB v7.3. Every cell voltage is stored on change, with its own
timestamps, as a MATLAB ``datetime`` object. HDF5 readers do not decode those, so
``_time_ms`` follows the object id into the ``#subsystem#/MCOS`` table.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

N_RACKS, N_CELLS, N_TEMPS = 9, 396, 216


def _time_ms(h5: h5py.File, node: h5py.Dataset) -> np.ndarray:
    """Decode one MATLAB datetime array to milliseconds since 1970."""
    object_id = int(node[...].ravel()[4])
    table = h5["#subsystem#/MCOS"]
    return h5[table[0, object_id + 1]][...].ravel().astype(float)


def _on_grid(h5: h5py.File, group: h5py.Group, grid_ms: np.ndarray) -> np.ndarray:
    """Last reported value at each grid time (NaN before the first report)."""
    t, v = _time_ms(h5, group["t"]), group["value"][...].ravel()
    if t.size != v.size:
        raise ValueError(f"time/value length mismatch in {group.name}: {t.size} vs {v.size}")
    k = np.searchsorted(t, grid_ms, side="right") - 1
    return np.where(k >= 0, v[np.clip(k, 0, None)], np.nan)


def operation_names(h5: h5py.File) -> list[str]:
    root = h5[next(k for k in h5 if not k.startswith("#"))]
    return sorted((k for k in root if k.startswith("Operation")), key=lambda s: int(s[9:]))


def read_operation(h5: h5py.File, name: str, step_s: float = 60.0) -> dict:
    """One charge or discharge run: voltages (time, rack, cell) and temperatures."""
    root = h5[next(k for k in h5 if not k.startswith("#"))]
    op = root[name]
    t0, t1 = _time_ms(h5, op["StartTime"])[0], _time_ms(h5, op["EndTime"])[0]
    grid = np.arange(t0, t1 + 1, step_s * 1000.0)
    volts = np.full((grid.size, N_RACKS, N_CELLS), np.nan)
    temps = np.full((grid.size, N_RACKS, N_TEMPS), np.nan)
    for r in range(N_RACKS):
        rack = op[f"Rack{r + 1}"]
        for c in range(N_CELLS):
            if f"Voltage{c + 1}" in rack:
                volts[:, r, c] = _on_grid(h5, rack[f"Voltage{c + 1}"], grid)
        for c in range(N_TEMPS):
            if f"Temperature{c + 1}" in rack:
                temps[:, r, c] = _on_grid(h5, rack[f"Temperature{c + 1}"], grid)
    return {
        "name": name,
        "type": "".join(map(chr, op["Type"][...].ravel())),
        "start": pd.Timestamp(t0, unit="ms"),
        "hours": (t1 - t0) / 3.6e6,
        "current_a": float(op["CurrentMean"][0, 0]),
        "volts": volts,
        "temps": temps,
    }


def cell_deviation(volts: np.ndarray, tail: float) -> np.ndarray:
    """Mean gap between each cell and its rack median over the last ``tail`` of a run (V).

    LFP voltage is flat at mid SOC, so differences are only informative near the end
    of charge or discharge.
    """
    n = volts.shape[0]
    part = volts[int(n * (1 - tail)):]
    return np.nanmean(part - np.nanmedian(part, axis=2, keepdims=True), axis=0)


def analyse_file(path: Path, step_s: float = 60.0, tail: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per rack and run spreads, per cell and run deviations)."""
    racks, cells = [], []
    with h5py.File(path) as h5:
        for name in operation_names(h5):
            op = read_operation(h5, name, step_s)
            spread = np.nanmax(op["volts"], axis=2) - np.nanmin(op["volts"], axis=2)
            t_spread = np.nanmax(op["temps"], axis=2) - np.nanmin(op["temps"], axis=2)
            dev = cell_deviation(op["volts"], tail)
            for r in range(N_RACKS):
                racks.append({"file": path.stem, "operation": name, "type": op["type"],
                              "start": op["start"], "hours": op["hours"],
                              "current_a": op["current_a"], "rack": r + 1,
                              "dv_max": np.nanmax(spread[:, r]), "dv_mean": np.nanmean(spread[:, r]),
                              "dt_max": np.nanmax(t_spread[:, r]),
                              "t_max": np.nanmax(op["temps"][:, r])})
                cells.append(pd.DataFrame({"file": path.stem, "operation": name, "type": op["type"],
                                           "rack": r + 1, "cell": np.arange(1, N_CELLS + 1),
                                           "dev_v": dev[r]}))
    return pd.DataFrame(racks), pd.concat(cells, ignore_index=True)


def classify_cells(cells: pd.DataFrame, threshold_v: float) -> pd.DataFrame:
    """Sort outlier cells by the sign of their deviation at both ends of the cycle.

    * high on charge and low on discharge: reaches both limits first, consistent with
      low capacity or high resistance;
    * the same sign at both ends: shifted state of charge, consistent with imbalance.

    This is a screening rule on measured voltages, not a confirmed diagnosis.
    """
    med = (cells.groupby(["rack", "cell", "type"])["dev_v"].median().unstack("type")
           .reindex(columns=["Charge", "Discharge"]))
    c, d = med["Charge"], med["Discharge"]
    big_c, big_d = c.abs() >= threshold_v, d.abs() >= threshold_v
    label = np.select(
        [big_c & big_d & (c > 0) & (d < 0), big_c & big_d & (np.sign(c) == np.sign(d)),
         big_c & ~big_d, big_d & ~big_c],
        ["low capacity / high resistance", "SOC offset (imbalance)",
         "outlier at end of charge only", "outlier at end of discharge only"],
        default="",
    )
    out = med.assign(pattern=label).reset_index()
    return out[out["pattern"] != ""].reset_index(drop=True)


def rack_trace(path: Path, operation: str, rack: int, cell: int, step_s: float) -> pd.DataFrame:
    """One cell against the spread of its own rack during one run."""
    with h5py.File(path) as h5:
        v = read_operation(h5, operation, step_s)["volts"][:, rack - 1]
    others = np.delete(v, cell - 1, axis=1)
    return pd.DataFrame({"minute": np.arange(len(v)) * step_s / 60, "rack": rack, "cell": cell,
                         "cell_v": v[:, cell - 1], "median_v": np.nanmedian(others, axis=1),
                         "min_v": np.nanmin(others, axis=1), "max_v": np.nanmax(others, axis=1)})
