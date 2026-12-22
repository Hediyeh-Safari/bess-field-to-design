# Methods

Positive power is discharge. Power is per unit of rated energy (1/h), as in the source data.
All thresholds are in `config.yaml`.

## Validation (`validate.py`)
1. Split the 10 s AC power of PSE Glacier into charge and discharge half-cycles.
2. Keep those in the three test periods that run at C/2.2, C/4 or C/6 (within 6%).
3. Integrate energy between 82% and 10% SOC, the window in PNNL-29378.
4. Compare medians with Table 2.5 (energy) and Tables 2.2 to 2.4 (efficiency without auxiliaries).

The test periods were located in the released record from repeated full cycles at the test rates,
because the record gives elapsed time only.

## Availability (`kpi.py`)
The plant counts as dispatched when the median string power is above a threshold. A string that is
idle at such a time is offline, unless it is empty or full. Availability is the share of dispatched
samples in which the string was not offline.

## Capacity and fade (`kpi.py`)
Capacity = discharged AC energy / SOC change, for discharges of at least 50% SOC. The string SOC is
relative to the *current* full pack, so this ratio follows the remaining capacity. For each string,
30-day medians give a Theil-Sen slope, which resists outliers. The fleet value is the median over
strings, with a bootstrap over strings. The interval covers differences between strings only, not
the choice of depth filter or errors in the SOC estimate of the battery management system.

## Outages (`rca.py`)
Outages that start within 10 minutes of each other form one group. Categories, first match wins:

1. Stayed off after a shared trip: off more than three times as long as the group's median.
2. Several blocks together.
3. One block together.
4. Single string at least 8 °C hotter than its peers in the hour before.
5. Single string near an SOC limit.
6. Single string with no visible precursor.

Lost energy is the median power of the other strings, summed over the outage.

## Cells (`cells.py`)
For each run, the deviation of a cell is its mean distance from the rack median over the last 10%
of the run, where LFP voltage is no longer flat. A cell is flagged when the median over runs is at
least 15 mV. The files store times as MATLAB `datetime` objects, which are decoded here from HDF5.

## Ageing (`degradation.py`)
Loss = k_cal · t^0.526 + k_cyc · EFC^0.828, with NREL's parameters for a 250 Ah LFP cell.
Temperature, SOC distribution, depth, rate and cycles come from the EPRI_LFP1 record. The curve is
then multiplied by one factor so that its loss over the measured span equals the field loss. This
treats the battery as new at the start of the record. The temperature is the hottest sensor of each
string, which makes the lab estimate high and the field-to-lab factor low.

## Energy sizing (`sizing.py`)
POI energy = installed × ageing × usable share × network efficiency − auxiliaries × duration.
At each top-up, the model buys the fewest 5 MWh blocks that hold 400 MWh until the next top-up.

## Collector (`mv.py`, `review.py`)
- Stations: the fewest that deliver full POI power, plus auxiliaries, with one station out.
- Cables: the smallest that carries the current after derating and withstands the fault heating.
- Load flow: backward/forward sweep. Fault: IEC 60909 for the grid, plus inverters at 1.2 pu.
- Sizing and load flow are repeated until installed energy and auxiliary load agree.
