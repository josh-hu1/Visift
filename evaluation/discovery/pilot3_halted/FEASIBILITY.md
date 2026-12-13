# Pilot 3 feasibility checks that failed

All checks ran on 2026-12-13 between 22:02 and 22:12 UTC, before any freeze or rating.

## 1. Shared-trend decoys from the approved sources (stopping rule 2; Josh chose a replacement)

- **NYC taxi trips** (seaborn `taxis`, 6,433 trips, March 2019). Detrended by hour of day and a
  211-trip (about one day) rolling mean. Shuffling the residuals of the second column leaves a raw rho
  of 0.019 (distance vs tip), 0.012 (fare vs tip), -0.010 (tip vs tolls), 0.019 (fare vs tolls),
  -0.014 (distance vs tolls), 0.019 (tolls vs total) and 0.016 (tip vs total). All fall below the 0.10
  floor: trip-to-trip variation swamps the month's trend.
- **Dow Jones vs Arctic sea ice.** The seaborn `dowjones` series runs from December 1914 to 1968 and
  `seaice` from 1980 to 2019. They never overlap.
- Replacement chosen by Josh at 22:05: Seatbelts (monthly, 1969 to 1984) and airquality (daily, 1973).

## 2. Chance decoy from Black cherry trees (stopping rule 2; Josh chose "two from Tips")

Trees has three numeric columns. Girth vs Height is a pool item and Girth vs Volume an answer-key item;
the remaining pair, Height vs Volume, has |rho| 0.58, which fails the sibling screen (original
|rho| must be below 0.3).

## 3. Chance decoys from Tips (found in build run 1; not decided before the halt)

Tips has only two numeric columns with more than 10 values (total_bill, tip), and that pair is an
answer-key item. Tips cannot supply any chance decoy; the "two from Tips" option, which I offered,
was infeasible. Across all five reserved datasets, the unused scatter pairs were:

| Dataset | Pair | n | 97.5th-percentile shuffle abs(rho) | Sibling screen |
|---|---|---|---|---|
| Auto MPG | acceleration vs model_year | 398 | 0.109 | passes (used in run 1) |
| Penguins | bill_depth vs bill_length | 342 | 0.129 | passes (used in run 1) |
| Auto MPG | mpg vs weight | 398 | 0.110 | original abs(rho) 0.87 |
| Auto MPG | mpg vs acceleration | 398 | 0.098 | original 0.44 |
| Auto MPG | displacement vs acceleration | 398 | 0.103 | original 0.50 |
| Auto MPG | displacement vs model_year | 398 | 0.105 | original 0.31 |
| Auto MPG | horsepower vs acceleration | 392 | 0.105 | original 0.66 |
| Auto MPG | horsepower vs model_year | 392 | 0.106 | original 0.39 |
| Auto MPG | weight vs acceleration | 398 | 0.097 | original 0.40 |
| Auto MPG | weight vs model_year | 398 | 0.108 | mpg (abs(rho) 0.87 with weight) appears beside model_year |
| Trees | Height vs Volume | 31 | 0.426 | original 0.58 |
| Penguins | bill_length vs flipper_length | 342 | 0.117 | original 0.67 |
| Penguins | flipper_length vs body_mass | 342 | 0.121 | original 0.84 |
| Titanic | age vs fare | 1,045 | 0.063 | passes, but chance cannot reach the floor |

At most 2 of the 4 planned chance decoys could be built.

## 4. Shared-trend decoys fail P2 by construction (found in build run 1; not decided before the halt)

The frozen pipeline order checks support (FDR, floor, replication) before the detrended test, so a
decoy whose raw effect does not replicate is labelled "not supported", not "shared trend only". In
run 1, 3 of 4 shared-trend decoys were "not supported" (Seatbelts drivers vs kms, DriversKilled vs
drivers, front vs rear; each failed replication in contiguous halves). Missing 3 of 4 is a stop
condition under P2, so the pilot would have stopped whatever the raters did.

Run 2 (unapproved rule, see README) redrew Seatbelts decoys that replicate. One of them,
DriversKilled vs PetrolPrice, kept a detrended rho of -0.19 after its residuals were block-shuffled,
so the pipeline calls it real and P2 would still miss it. A 13-month window on 192 months leaves
enough slow variation in the residuals for a block shuffle to correlate by chance.

## What the checks say about the design

Fresh controls with known truth are hard to build from small public tables: chance decoys need small n
and no well-known sibling relationship, and shared-trend decoys need series whose shared trend is large
relative to their short-run noise, yet whose shuffled residuals do not correlate by chance. Neither
requirement was checked against the data before the proposal fixed the sources.
