# N2a — Experiment 2, Stage A: v1 networks on all drivers with race-situation inputs

Validation only (2025 rounds 1–12). Test split (2025 rounds 13–24): its rows
were dropped by `row_id` right after reading the v1 files (which hold all
splits); no test input, label or score was used, and the new inputs were
never computed for those races. The `n2a.py` docstring says "never loaded";
this sentence is the precise statement. Design: [D13](../../docs/decisions.md#d13--experiment-2-design-n2).
Brief: [N2a](../../docs/handoff/prompts/N2a-all-drivers-context.md).

Sources of every number below (tracked byte copies of the run outputs):

- [N2a-inputs.json](N2a-inputs.json) = `data/processed/v2/n2/inputs.json`
- [N2a-smoke.json](N2a-smoke.json) = `runs/v2/n2/smoke.json`
- [N2a-validation.json](N2a-validation.json) = `runs/v2/n2/validation.json`
- [N2a-freeze.json](N2a-freeze.json): hashes of the chosen variant
- Stopping epochs and fit times: `runs/v2/n2/fits/k*/<run>/history.json` and
  `done.json`, hashed in the freeze (chosen variant).

Seed means in the tables are plain means of the per-seed values in
N2a-validation.json and are descriptive only.

## What Stage A changes against experiment 1

Only the inputs. Everything else is experiment 1 as frozen:

- Same rows, labels, eligibility and split (`manifests/splits.json`): train
  2022–2024 (53 races, 55,797 rows, 1,706 tyre changes), validation 2025
  rounds 1–12 (10 races, 10,415 rows, 296 changes).
- The 15 v1 inputs are the unchanged bytes of `data/processed/v1` (tabular
  rows and windows); the two new inputs are appended. Tabular models read 17
  inputs and GRU/TCN read 15-lap windows with 18 channels (17 + `is_pad`,
  same padding as v1 `windows.py`, history laps without their own sample row
  included).
- Networks: the v1 **final** configs (`configs/final/{mlp,gru,tcn}.yaml`,
  identical to the configs saved in the nine v1 final runs), seeds 42–44.
  Only `input_size` changes. N1 had used the D6 starting configs
  (`configs/*.yaml`); Stage A uses the tuned finals because it is compared
  with the v1 final networks.
- Early stopping on validation AP, threshold = argmax validation lap F1
  (ties to the larger threshold), BCE without class weights, bias at train
  log-odds: all as in v1.

Pipeline check ([N2a-smoke.json](N2a-smoke.json)): refitting v1 MLP seed 42
through the N2a code on the 15 v1 inputs gives validation AP 0.1554 and lap
F1 0.2394, against the saved v1 run's 0.1549 and 0.2396. The inputs are byte-identical,
so the small gap is not from the data; a different software or hardware
environment is the likely cause (not verified).

## The two inputs and why they are relative to each driver

For every driver d and lap t, at the cutoff T = Time(t) of that driver:

1. `position_gain` = position at lap t−1 minus position at lap t (0 when either
   is unknown; observed on 98.2% of training rows).
2. `nearby_rival_pits_2_k` = number of distinct cars that are not d's
   race-local teammates, that entered the pits in (T(t−2), T] with their
   in-lap finished by T, and that were at most k places from d when they
   entered (positions read from each car's latest completed lap before the
   entry).

These are the S3 definitions (`s3_data.traffic_context`), recomputed in the
new module `src/pitstop/n2_data.py` for every driver and both radii; the
frozen S3 file is only imported, not edited.

Why relative to each driver: the question for driver d is whether *his* race
situation calls for a stop: rivals near *him* pitting (undercut/overcut
pressure) and *his* places gained or lost. A field-wide count (v1
`rival_pits_2`) is the same for the leader and for the last car. Computing
the inputs relative to each driver lets one all-driver network learn this
pattern from 20 drivers' examples, and the same definition applies unchanged
to Verstappen in Stage B.

Training coverage: a rival entry within k places occurs on 14.7% (k = 2) and
19.9% (k = 3) of training rows; the tyre-change rate on those rows is 5.4%
and 5.3%, against 3.1% overall. 547 training rows have at least one entry
whose positions were unknown; such entries are not counted (as in S3).

## Causality and reproduction checks ([N2a-inputs.json](N2a-inputs.json))

- 200 seeded training rows (seed 42; 27 drivers, 51 races) recomputed from
  full-field data truncated at T (all cars' laps with Time ≤ T, later pit
  entries removed): `position_gain` and the nearby counts at k = 2 and k = 3
  equal the full-run values (atol 1e-6).
- Verstappen at k = 2: all 2,977 S3 rows (`data/processed/v2/s3/features.parquet`)
  are reproduced exactly, including the coverage columns.
- Every real (non-padded) v1 window step has a value for both inputs; each
  window's last step equals its tabular row.
- Scaling of the two new inputs (mean and standard deviation, ddof 0) is
  fitted on the 55,797 training rows only; the 15 v1 inputs keep the v1
  scaling.
- Unit tests (`tests/test_n2a.py`): the k boundary (k places in, k+1 out),
  teammate exclusion and race-local teammates, entries after T, in-laps
  finishing after T, generated in-laps, race resets, truncation equality,
  equality with the S3 function at k = 2, train-only scaling and channel
  placement before `is_pad`.

## How k was chosen

Rule fixed in `configs/v2/n2a.yaml` before any fit: the variant with the higher
mean validation AP (all drivers) over its 9 network runs; a tie keeps the
smaller k. This is the v1 selection metric. Both variants were fitted
(18 fits) and both are reported; only the chosen one is frozen for Stage B.

### Mean validation AP per variant

| variant | mean validation AP (9 runs) |
| --- | --- |
| k2 | 0.1442 |
| k3 | 0.1456 |

**Chosen: k = 3** (0.1456 against 0.1442). The difference is far smaller than
the seed-to-seed spread of single runs (AP 0.137–0.156), so k = 3 and k = 2
are practically equivalent on this metric; k = 3 is kept because the rule
says so.

D8 was applied before any result was written: no validation AP or F1 above
0.6 in any group (overall, green, SC/VSC, special tyre rule) for any run,
for all drivers or for Verstappen, so no leak audit was required
(`d8_leakage_alarm` in N2a-validation.json).

## Results on validation (2025 rounds 1–12)

All drivers: 10 races, 10,415 laps, 296 tyre changes. Verstappen: 8 races,
482 laps, 15 changes; his values use the same all-driver threshold of each
run. v1 rows are the nine v1 final network runs, recomputed from their saved
validation predictions and frozen thresholds; the recomputed all-driver
values equal `reports/validation-v1.json`. Event metrics follow D8 (an alarm
counts if a change follows within k = 1 or 2 laps; the event k is unrelated
to the radius k). AP 95% intervals come from a race bootstrap (B = 1000, seed
42); differences come from a paired race bootstrap against the v1 run with the
same architecture and seed.

### All drivers: per network and seed

| network | seed | block | AP | AP 95% | lap F1 | event k=1 recall | event k=1 precision | event k=1 F1 | false alarms / race | event k=2 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp | 42 | v1 | 0.155 | [0.103, 0.199] | 0.240 | 0.345 | 0.330 | 0.337 | 33.30 | 0.392 |
| mlp | 42 | k2 | 0.148 | [0.098, 0.195] | 0.233 | 0.324 | 0.324 | 0.324 | 32.10 | 0.390 |
| mlp | 42 | k3 | 0.147 | [0.093, 0.198] | 0.229 | 0.334 | 0.320 | 0.327 | 34.40 | 0.385 |
| mlp | 43 | v1 | 0.146 | [0.104, 0.186] | 0.239 | 0.334 | 0.342 | 0.338 | 30.60 | 0.393 |
| mlp | 43 | k2 | 0.153 | [0.095, 0.204] | 0.234 | 0.328 | 0.328 | 0.328 | 31.80 | 0.391 |
| mlp | 43 | k3 | 0.156 | [0.099, 0.204] | 0.231 | 0.304 | 0.327 | 0.315 | 30.30 | 0.379 |
| mlp | 44 | v1 | 0.149 | [0.102, 0.193] | 0.233 | 0.355 | 0.316 | 0.334 | 36.10 | 0.403 |
| mlp | 44 | k2 | 0.152 | [0.102, 0.196] | 0.226 | 0.382 | 0.310 | 0.342 | 42.60 | 0.418 |
| mlp | 44 | k3 | 0.152 | [0.100, 0.198] | 0.229 | 0.378 | 0.318 | 0.345 | 40.60 | 0.418 |
| gru | 42 | v1 | 0.144 | [0.084, 0.208] | 0.235 | 0.463 | 0.293 | 0.359 | 53.70 | 0.441 |
| gru | 42 | k2 | 0.139 | [0.085, 0.194] | 0.247 | 0.429 | 0.309 | 0.359 | 45.50 | 0.431 |
| gru | 42 | k3 | 0.144 | [0.091, 0.198] | 0.235 | 0.375 | 0.303 | 0.335 | 39.30 | 0.401 |
| gru | 43 | v1 | 0.146 | [0.087, 0.205] | 0.235 | 0.274 | 0.346 | 0.306 | 20.80 | 0.357 |
| gru | 43 | k2 | 0.145 | [0.084, 0.208] | 0.240 | 0.395 | 0.303 | 0.343 | 40.90 | 0.413 |
| gru | 43 | k3 | 0.143 | [0.086, 0.202] | 0.236 | 0.503 | 0.279 | 0.359 | 62.90 | 0.442 |
| gru | 44 | v1 | 0.150 | [0.087, 0.211] | 0.228 | 0.412 | 0.278 | 0.332 | 50.30 | 0.409 |
| gru | 44 | k2 | 0.137 | [0.081, 0.199] | 0.238 | 0.341 | 0.328 | 0.334 | 32.60 | 0.399 |
| gru | 44 | k3 | 0.140 | [0.082, 0.210] | 0.245 | 0.490 | 0.295 | 0.368 | 55.80 | 0.453 |
| tcn | 42 | v1 | 0.149 | [0.097, 0.195] | 0.238 | 0.432 | 0.284 | 0.343 | 52.20 | 0.426 |
| tcn | 42 | k2 | 0.138 | [0.092, 0.182] | 0.243 | 0.449 | 0.296 | 0.357 | 52.20 | 0.433 |
| tcn | 42 | k3 | 0.144 | [0.101, 0.186] | 0.245 | 0.375 | 0.333 | 0.353 | 34.70 | 0.408 |
| tcn | 43 | v1 | 0.136 | [0.099, 0.173] | 0.227 | 0.405 | 0.295 | 0.342 | 48.00 | 0.412 |
| tcn | 43 | k2 | 0.140 | [0.094, 0.186] | 0.237 | 0.375 | 0.323 | 0.347 | 35.90 | 0.403 |
| tcn | 43 | k3 | 0.141 | [0.096, 0.183] | 0.228 | 0.429 | 0.282 | 0.340 | 52.40 | 0.402 |
| tcn | 44 | v1 | 0.137 | [0.089, 0.177] | 0.234 | 0.318 | 0.330 | 0.323 | 30.10 | 0.371 |
| tcn | 44 | k2 | 0.146 | [0.095, 0.196] | 0.250 | 0.419 | 0.325 | 0.366 | 38.80 | 0.420 |
| tcn | 44 | k3 | 0.144 | [0.095, 0.192] | 0.242 | 0.409 | 0.312 | 0.354 | 38.30 | 0.408 |

### All drivers: seed means

| network | block | AP | lap F1 | event k=1 F1 | false alarms / race |
| --- | --- | --- | --- | --- | --- |
| mlp | v1 | 0.150 | 0.237 | 0.337 | 33.33 |
| mlp | k2 | 0.151 | 0.231 | 0.331 | 35.50 |
| mlp | k3 | 0.151 | 0.230 | 0.329 | 35.10 |
| gru | v1 | 0.147 | 0.232 | 0.332 | 41.60 |
| gru | k2 | 0.140 | 0.242 | 0.346 | 39.67 |
| gru | k3 | 0.142 | 0.239 | 0.354 | 52.67 |
| tcn | v1 | 0.141 | 0.233 | 0.336 | 43.43 |
| tcn | k2 | 0.142 | 0.244 | 0.357 | 42.30 |
| tcn | k3 | 0.143 | 0.238 | 0.349 | 41.80 |

### All drivers: k3 minus v1, same seed (paired race bootstrap, 95%)

| network | seed | AP difference | 95% | lap F1 difference | 95% |
| --- | --- | --- | --- | --- | --- |
| mlp | 42 | -0.008 | [-0.013, +0.005] | -0.010 | [-0.041, +0.017] |
| mlp | 43 | +0.009 | [-0.008, +0.023] | -0.009 | [-0.024, +0.007] |
| mlp | 44 | +0.003 | [-0.005, +0.012] | -0.004 | [-0.019, +0.011] |
| gru | 42 | +0.000 | [-0.030, +0.023] | +0.000 | [-0.034, +0.035] |
| gru | 43 | -0.003 | [-0.015, +0.012] | +0.002 | [-0.036, +0.047] |
| gru | 44 | -0.010 | [-0.023, +0.013] | +0.017 | [-0.005, +0.047] |
| tcn | 42 | -0.006 | [-0.023, +0.014] | +0.007 | [-0.015, +0.035] |
| tcn | 43 | +0.005 | [-0.010, +0.015] | +0.001 | [-0.020, +0.022] |
| tcn | 44 | +0.007 | [-0.012, +0.032] | +0.008 | [-0.033, +0.049] |

### Verstappen: per network and seed

| network | seed | block | AP | AP 95% | lap F1 | event k=1 recall | event k=1 precision | event k=1 F1 | false alarms / race | event k=2 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp | 42 | v1 | 0.202 | [0.140, 0.356] | 0.207 | 0.200 | 0.357 | 0.256 | 1.12 | 0.256 |
| mlp | 42 | k2 | 0.210 | [0.145, 0.422] | 0.286 | 0.267 | 0.308 | 0.286 | 1.12 | 0.286 |
| mlp | 42 | k3 | 0.193 | [0.125, 0.430] | 0.312 | 0.333 | 0.412 | 0.368 | 1.25 | 0.368 |
| mlp | 43 | v1 | 0.201 | [0.149, 0.341] | 0.256 | 0.333 | 0.333 | 0.333 | 2.00 | 0.353 |
| mlp | 43 | k2 | 0.203 | [0.135, 0.428] | 0.258 | 0.267 | 0.375 | 0.312 | 1.25 | 0.331 |
| mlp | 43 | k3 | 0.191 | [0.135, 0.386] | 0.267 | 0.267 | 0.400 | 0.320 | 1.12 | 0.339 |
| mlp | 44 | v1 | 0.182 | [0.117, 0.352] | 0.242 | 0.267 | 0.333 | 0.296 | 1.50 | 0.316 |
| mlp | 44 | k2 | 0.280 | [0.194, 0.475] | 0.303 | 0.333 | 0.389 | 0.359 | 1.38 | 0.381 |
| mlp | 44 | k3 | 0.272 | [0.169, 0.471] | 0.303 | 0.333 | 0.389 | 0.359 | 1.38 | 0.381 |
| gru | 42 | v1 | 0.177 | [0.105, 0.498] | 0.241 | 0.533 | 0.302 | 0.386 | 3.75 | 0.422 |
| gru | 42 | k2 | 0.160 | [0.100, 0.337] | 0.263 | 0.400 | 0.391 | 0.396 | 1.75 | 0.417 |
| gru | 42 | k3 | 0.228 | [0.130, 0.415] | 0.270 | 0.333 | 0.364 | 0.348 | 1.75 | 0.367 |
| gru | 43 | v1 | 0.221 | [0.117, 0.511] | 0.261 | 0.200 | 0.375 | 0.261 | 0.62 | 0.261 |
| gru | 43 | k2 | 0.162 | [0.101, 0.341] | 0.270 | 0.333 | 0.318 | 0.326 | 1.88 | 0.326 |
| gru | 43 | k3 | 0.168 | [0.100, 0.393] | 0.267 | 0.400 | 0.367 | 0.383 | 2.38 | 0.383 |
| gru | 44 | v1 | 0.200 | [0.112, 0.418] | 0.350 | 0.467 | 0.360 | 0.406 | 2.00 | 0.406 |
| gru | 44 | k2 | 0.216 | [0.133, 0.439] | 0.286 | 0.200 | 0.500 | 0.286 | 0.38 | 0.286 |
| gru | 44 | k3 | 0.166 | [0.109, 0.415] | 0.304 | 0.467 | 0.355 | 0.403 | 2.50 | 0.423 |
| tcn | 42 | v1 | 0.144 | [0.101, 0.301] | 0.204 | 0.333 | 0.235 | 0.276 | 3.25 | 0.312 |
| tcn | 42 | k2 | 0.249 | [0.150, 0.473] | 0.390 | 0.533 | 0.500 | 0.516 | 1.62 | 0.571 |
| tcn | 42 | k3 | 0.225 | [0.149, 0.438] | 0.235 | 0.333 | 0.421 | 0.372 | 1.38 | 0.391 |
| tcn | 43 | v1 | 0.160 | [0.122, 0.354] | 0.208 | 0.333 | 0.242 | 0.281 | 3.12 | 0.345 |
| tcn | 43 | k2 | 0.236 | [0.140, 0.426] | 0.343 | 0.467 | 0.500 | 0.483 | 1.25 | 0.565 |
| tcn | 43 | k3 | 0.173 | [0.132, 0.403] | 0.316 | 0.600 | 0.333 | 0.429 | 3.50 | 0.448 |
| tcn | 44 | v1 | 0.226 | [0.142, 0.403] | 0.357 | 0.333 | 0.385 | 0.357 | 1.00 | 0.357 |
| tcn | 44 | k2 | 0.250 | [0.159, 0.418] | 0.410 | 0.533 | 0.500 | 0.516 | 1.50 | 0.537 |
| tcn | 44 | k3 | 0.260 | [0.195, 0.426] | 0.378 | 0.467 | 0.409 | 0.436 | 1.62 | 0.483 |

### Verstappen: seed means

| network | block | AP | lap F1 | event k=1 F1 | false alarms / race |
| --- | --- | --- | --- | --- | --- |
| mlp | v1 | 0.195 | 0.235 | 0.295 | 1.54 |
| mlp | k2 | 0.231 | 0.282 | 0.319 | 1.25 |
| mlp | k3 | 0.218 | 0.294 | 0.349 | 1.25 |
| gru | v1 | 0.199 | 0.284 | 0.351 | 2.12 |
| gru | k2 | 0.179 | 0.273 | 0.336 | 1.33 |
| gru | k3 | 0.187 | 0.280 | 0.378 | 2.21 |
| tcn | v1 | 0.177 | 0.257 | 0.305 | 2.46 |
| tcn | k2 | 0.245 | 0.381 | 0.505 | 1.46 |
| tcn | k3 | 0.220 | 0.310 | 0.412 | 2.17 |

### Verstappen: k3 minus v1, same seed (paired race bootstrap, 95%)

| network | seed | AP difference | 95% | lap F1 difference | 95% |
| --- | --- | --- | --- | --- | --- |
| mlp | 42 | -0.010 | [-0.041, +0.117] | +0.106 | [-0.017, +0.333] |
| mlp | 43 | -0.011 | [-0.043, +0.105] | +0.010 | [-0.232, +0.221] |
| mlp | 44 | +0.090 | [-0.004, +0.186] | +0.061 | [-0.027, +0.160] |
| gru | 42 | +0.050 | [-0.178, +0.157] | +0.029 | [-0.082, +0.089] |
| gru | 43 | -0.053 | [-0.193, +0.034] | +0.006 | [-0.211, +0.270] |
| gru | 44 | -0.034 | [-0.149, +0.069] | -0.046 | [-0.191, +0.146] |
| tcn | 42 | +0.081 | [-0.020, +0.168] | +0.031 | [-0.062, +0.129] |
| tcn | 43 | +0.013 | [-0.026, +0.070] | +0.107 | [-0.039, +0.332] |
| tcn | 44 | +0.034 | [-0.024, +0.130] | +0.021 | [-0.084, +0.148] |

## Stopping epochs (chosen variant k = 3, from `history.json`)

| network | seed 42 | seed 43 | seed 44 |
| --- | --- | --- | --- |
| mlp | 13 | 16 | 11 |
| gru | 13 | 12 | 15 |
| tcn | 6 | 12 | 14 |

## Reading

- **All drivers: no measurable change.** For each network and seed, the race-situation
  inputs leave AP and lap F1 within the paired 95% interval of the v1 run (all 9
  comparisons at k = 3 include 0). Seed-mean AP: MLP 0.151 vs 0.150, GRU 0.142
  vs 0.147, TCN 0.143 vs 0.141. The networks do not rank tyre changes better
  across the field.
- **Verstappen: higher means, but no single-seed difference is resolved.** Over
  8 races and 15 changes, seed-mean AP rises for MLP (0.218 vs 0.195) and TCN
  (0.220 vs 0.177) and falls for GRU (0.187 vs 0.199). Seed-mean false alarms
  per race fall for MLP and TCN. Every paired 95% interval for AP and lap F1
  includes 0; the intervals are wide (often ±0.1 AP) because there are only 8
  races.
- At k = 2 the Verstappen values of TCN are higher than at k = 3 (seed-mean AP
  0.245, event F1 0.505). This was not used to choose k: the rule is all-driver
  validation AP, fixed before fitting, and Verstappen's 8 races are too few to
  choose on.
- Stage A therefore does not show that the race situation improves the
  networks for the field; it is the starting point for Stage B, which adapts
  the networks to Verstappen.

## Resources (CPU, macOS arm64, `OMP_NUM_THREADS=1`)

- prepare 30.1 s, peak 571 MiB; smoke (1 GRU epoch) 3.9 s, 722 MiB.
- 18 fits: 3,328.4 s in total (sum of `elapsed_seconds` in the runs'
  `done.json`), peak 1,109 MiB resident (`peak_rss_mib` of the last fit).
  Per fit: MLP 1–3 s, GRU 26–34 s, TCN 399–643 s.
- Validation evaluation: 222.6 s, 319 MiB. No compute handoff was needed.

## Not in this task

No test read, no fine-tuning (Stage B is N2b), no dashboard change. Runs and
data are not committed; they are packaged as `runs-v2-n2a.tar.gz` with a
`.sha256` file (see PROJECT_STATE.md).
