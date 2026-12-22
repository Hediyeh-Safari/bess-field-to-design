# BESS field to design

What do real grid batteries teach us about sizing the next one? This project measures
availability, capacity loss, efficiency and outages from public telemetry of operating LFP
batteries, then uses those numbers to size a 100 MW / 400 MWh plant and its 34.5 kV collector.

No synthetic data is used. Every input is public and is checked by checksum when downloaded.

![Energy plan](figures/7_energy_plan.png)

## Results

| Question | Answer | Source |
|---|---|---|
| Does the method match published tests? | 8 of 9 capacity tests within 0.02 of PNNL's values | PSE Glacier, 2 MW / 4.4 MWh |
| How fast does AC power follow a set-point step? | 97% of 978 steps reach 95% of target within one more 10 s sample | PSE Glacier |
| How available are the strings? | 97.1% on average, 88.3% for the worst of 34 | EPRI_LFP1, 882 days |
| How fast does capacity fall? | 4.0 to 4.9% per year, about twice the lab model at the same duty | EPRI_LFP1 |
| What is the round-trip efficiency? | 85.0%, or 80.2% with auxiliaries | EPRI_LFP1 |
| How does that compare? | US median 85.5% (201 plants); Intersect's Oberon I and II 90.8% | EIA-923, 2025 |
| Can one weak cell be found among 3,564? | Yes: rack 1, cell 324, in both October 2024 and May 2025 | Qu (2026) |
| What does it change in the design? | Buy 605 MWh at the start instead of 535, and 840 in total over 20 years instead of 610 | This model |

### Validation
![Validation](figures/1_validation.png)

The one mismatch is C/6 after cycle 2: 0.54 here, 0.62 published. The released record gives 0.52 to
0.54 at all three rates in that period, so I did not tune anything to close the gap.
Efficiency is within 0.02 of the report at C/2.2 and C/4, and 0.05 lower at C/6.

### Capacity
![Capacity](figures/2_capacity.png)

Capacity is discharge energy divided by the change in SOC. The rate is 4.9% per year when
discharges deeper than 50% count, and 4.0% when only those deeper than 80% count. That spread is
larger than the statistical interval (4.8 to 5.2%), so I quote the range. The design uses 4.9%,
and the 4.0% case is in `results/augmentation_options.csv`.

### Outages and evidence for root causes
![Availability](figures/3_availability.png)
![Outage map](figures/4_outage_map.png)

There were 973 outages of 15 minutes or more. Three strings lost 34% of all lost energy. In 99% of
outages the power command to the string was also gone, so the controller had taken the string out
of service. The data have no alarm log, so the groups say what the measurements show. They are
where an investigation would start, not confirmed root causes.

### Weak cell
![Weak cell](figures/5_weak_cell.png)

### US fleet
![US fleet](figures/6_us_fleet.png)

### Collector design
![One-line](figures/8_one_line.png)

The load flow and fault calculation are written from circuit equations and checked against
pandapower: POI power differs by 0.004%, losses by 0.3%, and the grid fault current is identical.
All limits are in [`results/design_review.csv`](results/design_review.csv).

## From field findings to design

| Seen in the field | Used in the design |
|---|---|
| Capacity fades about twice as fast as the lab model | Ageing curve scaled by 2.3 (1.9 with the slower estimate) |
| Usable capacity starts at 96% of rated, and typical deep discharges use 90% of it | Usable share of rated energy is 84%, including availability |
| Strings are out of service 2.9% of the time | Energy is increased to cover it |
| Auxiliary load rises with heat, from 0.15% to 0.28% of rated energy per hour | Sized for the 95th percentile, 0.37% |
| A few outages last days | Full POI power is kept with one PCS station out |
| Trips often hit several blocks together | Review shared supplies, controls and communication before release |
| SOC was corrected by 3% or more 823 times | Specify a full-charge calibration routine and SOC accuracy tests |

## Run it

```
pip install -e ".[dev]"
pytest
python -m bessfd.pipeline all
```

`all` downloads about 2.4 GB. The two telemetry stages peak at 1.2 and 2.4 GB of memory. Each stage also runs alone:
`download`, `validate`, `field`, `cells`, `fleet`, `design`, `figures`. The last two need only the
files in `results/`, so you can change [`config.yaml`](config.yaml) and redesign without any
download.

## Limits

- Battery ages at the start of the records are unknown, so "start" means the start of the record.
- The measured span is two years. Everything later is extrapolation.
- Supplier warranties are not public. The guarantee line in `config.yaml` (80% after 10 years,
  linear) is an assumption; 33 of 34 strings fade faster than it.
- Equipment and cable values are typical ones. Replace them with vendor data for a real project.
- Augmentation options are compared in MWh, without price forecasts or mobilisation costs.

More detail: [methods](docs/METHODS.md), [data](docs/DATA.md).

## License

Code: MIT. The ageing model is adapted from NREL's BLAST-Lite, see [NOTICE](NOTICE).
