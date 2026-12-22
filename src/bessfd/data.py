"""Download the public data sets and load the columns the analysis needs."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

_ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"
_PUDL = "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/v2026.12.0/{}"

# local name: (url, algorithm, checksum)
FILES = {
    "EPRI_LFP1.feather": (_ZENODO.format(22947521, "EPRI_LFP1.feather"),
                          "md5", "4f8fce7a32f8af60b74426c3afa8c650"),
    "PSE.feather": (_ZENODO.format(22947521, "PSE.feather"),
                    "md5", "ae4d51eb6e3511a00e741768f42ad953"),
    "202410.mat": (_ZENODO.format(20094787, "OperationCondition_202410_All.mat"),
                   "md5", "81697dd0dbe62b10ef4150a4a7369eeb"),
    "202505.mat": (_ZENODO.format(20094787, "OperationCondition_202505_All.mat"),
                   "md5", "39296427ef4222c9a2809caf93b37349"),
    "eia923_storage.parquet": (_PUDL.format("core_eia923__monthly_energy_storage.parquet"), "sha256",
                               "9729a024ebdca3b7426708183ab57a2ca1f0b6c316eb8b3490ba2a14582c2d58"),
    "eia_generators.parquet": (_PUDL.format("out_eia__yearly_generators.parquet"), "sha256",
                               "26c57808bb51b77f166be6b178b6ae25fbec9c1db68d9e423af36f4051da7508"),
}


def _digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download(folder: Path) -> None:
    """Fetch every file that is missing, and verify each checksum."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, algorithm, expected) in FILES.items():
        path = folder / name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            part = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
        if _digest(path, algorithm) != expected:
            raise ValueError(f"checksum mismatch: {path}. Delete it and download again.")
        print(f"ok {name}", flush=True)


def load_strings(path: Path) -> dict:
    """EPRI_LFP1 as aligned (time, string) arrays plus the site and auxiliary meters."""
    cols = ["HoursElapsed", "Meter", "Power", "RequestedPower", "SOC", "TempMax", "TempAmbient"]
    d = pl.read_ipc(path, columns=cols).with_columns(pl.col("Meter").cast(pl.String))
    s = d.filter(pl.col("Meter").str.starts_with("PAC"))

    def wide(value: str) -> pl.DataFrame:
        return s.pivot(on="Meter", index="HoursElapsed", values=value).sort("HoursElapsed")

    power = wide("Power")
    meters = power.columns[1:]
    arrays = {v: wide(v).select(meters).to_numpy() for v in ("RequestedPower", "SOC", "TempMax")}
    site = d.filter(pl.col("Meter") == "PGCP").sort("HoursElapsed")
    aux = d.filter(pl.col("Meter") == "PAUX").sort("HoursElapsed")
    t = power["HoursElapsed"].to_numpy()
    if not (np.array_equal(t, site["HoursElapsed"].to_numpy())
            and np.array_equal(t, aux["HoursElapsed"].to_numpy())):
        raise ValueError("meters are not on one time base")
    return {"t": t, "names": [m[3:] for m in meters], "power": power.select(meters).to_numpy(),
            "target": arrays["RequestedPower"], "soc": arrays["SOC"], "temp": arrays["TempMax"],
            "site_power": site["Power"].to_numpy(), "ambient": site["TempAmbient"].to_numpy(),
            "aux": aux["Power"].to_numpy()}


def load_pse(path: Path) -> pd.DataFrame:
    """PSE Glacier: AC power, set-point, auxiliary power and SOC at 10 s."""
    lazy = pl.scan_ipc(path).with_columns(pl.col("Meter").cast(pl.String))
    parts = {"PAC": {"Power": "ac", "RequestedPower": "target"}, "PDC": {"SOC": "soc"},
             "PAUX": {"Power": "aux"}}
    out = None
    for meter, cols in parts.items():
        x = (lazy.filter(pl.col("Meter") == meter)
             .select("HoursElapsed", *[pl.col(k).alias(v) for k, v in cols.items()])
             .collect(engine="streaming"))
        out = x if out is None else out.join(x, on="HoursElapsed", how="left")
    return out.sort("HoursElapsed").to_pandas()
