"""LFP capacity fade: NREL lab-based model, and scaling to a rate measured in the field.

The lab model is the ``Lfp_Gr_250AhPrismatic`` model of BLAST-Lite (P. Gasper et al., NREL,
fitted to ageing tests in doi:10.1016/j.est.2023.109042), re-implemented here for constant
conditions. ``tests/test_degradation.py`` checks it against numbers produced by BLAST-Lite.
"""
from __future__ import annotations

import numpy as np

# Parameters from BLAST-Lite 1.1.3, lfp_gr_250AhPrismatic_2019.py
# (c) 2023 Alliance for Energy Innovation, LLC, BSD-3-Clause; see NOTICE.
_P = {"p1": 8.37e4, "p2": -5.21e3, "p3": -3.56e3, "pcal": 0.526,
      "p4": 4.38e-8, "p5": 1.55e-8, "p6": 1.68e-7, "p7": 2.19e3, "p8": 1.55e5, "pcyc": 0.828}


def anode_potential(soc: np.ndarray) -> np.ndarray:
    """Graphite half-cell potential (V) at a cell SOC (Safari and Delacourt, 2011)."""
    x = 8.5e-3 + np.asarray(soc, dtype=float) * (0.78 - 8.5e-3)
    return (0.6379 + 0.5416 * np.exp(-305.5309 * x) + 0.044 * np.tanh(-(x - 0.1958) / 0.1088)
            - 0.1978 * np.tanh((x - 1.0571) / 0.0854) - 0.6875 * np.tanh((x + 0.0117) / 0.0529)
            - 0.0175 * np.tanh((x - 0.5692) / 0.0875))


def lab_loss(years: np.ndarray, *, temp_c: float, soc_samples: np.ndarray, efc_per_day: float,
             dod: float, c_rate: float) -> np.ndarray:
    """Fractional capacity loss after ``years`` at constant average conditions."""
    tk = temp_c + 273.15
    p = _P
    k_cal = float(np.mean(p["p1"] * np.exp(p["p2"] / tk)
                          * np.exp(p["p3"] * anode_potential(soc_samples) / tk)))
    k_cyc = (p["p4"] + p["p5"] * dod + p["p6"] * c_rate) * (np.exp(p["p7"] / tk)
                                                         + np.exp(-p["p8"] / tk))
    days = np.asarray(years, dtype=float) * 365.25
    return k_cal * days ** p["pcal"] + k_cyc * (days * efc_per_day) ** p["pcyc"]


def field_scale(field_fade_per_year: float, window_years: float, lab_window_loss: float) -> float:
    """Factor that makes the lab curve lose as much as the field did over the same window."""
    return field_fade_per_year * window_years / lab_window_loss
