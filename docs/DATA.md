# Data

| Files | Content | Source and license |
|---|---|---|
| `EPRI_LFP1.feather` | 34 LFP strings, site and auxiliary meters, 5 min, 882 days | PNNL and EPRI, [Zenodo 22947521](https://zenodo.org/records/22947521), CC BY 4.0 |
| `PSE.feather` | PSE Glacier, 2 MW / 4.4 MWh LFP, 10 s, 610 days | Same record |
| `202410.mat`, `202505.mat` | 9 racks × 396 LFP cells: voltage and temperature | Qu, [Zenodo 20094787](https://zenodo.org/records/20094787), CC BY 4.0; paper [arXiv 2601.03007](https://arxiv.org/abs/2601.03007) |
| `eia923_storage.parquet`, `eia_generators.parquet` | Monthly charge and discharge, plant data | EIA-923 and EIA-860 through [PUDL](https://catalyst.coop/pudl/) v2026.12.0, CC BY 4.0 |

Published values used for validation: PNNL-29378 (2019), <https://www.osti.gov/servlets/purl/1602252>.

URLs and checksums are in `src/bessfd/data.py`.

## Things to know
- String data in EPRI_LFP1 start around day 146. The site meter starts at day 0.
- The auxiliary meter starts later than the site meter, so efficiency with auxiliaries uses only the
  time both report.
- Temperatures outside −20 to 75 °C are treated as sensor faults.
- EIA rows with an efficiency outside 50 to 100% or more than 800 cycles a year are removed as
  reporting problems (30 of 231 plants).
- EIA plants report by themselves, and what they count as charging energy can differ.
