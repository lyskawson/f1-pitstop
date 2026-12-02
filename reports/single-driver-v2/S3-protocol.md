# Frozen S3 protocol

S3 adds two causal input blocks to the S2 Max Verstappen / Red Bull
comparison. The target stays a D2 tyre change on lap t+1, predicted at
`T = Time(t)`. S3 reuses the frozen S2 race blocks, roster, D3 eligibility,
focal keys, labels and the 15 S2 focal inputs. The 2025 blocks are outside
S3 and are not loaded by the S3 bundles. [Task brief](../../docs/handoff/prompts/S3-causal-stop-history.md) ·
[S2 protocol](S2-protocol.md) · [Configuration](../../configs/v2/s3.yaml)

## Confirmed tyre-change history

A pit visit is a real in-lap L with a pit entry. It supports a past tyre
change when the exact real out-lap L+1 exists and the pair passes the D2
change rules: valid pit exit after the entry, known compounds and integer
tyre ages on both laps, the next FastF1 Stint and either a compound change
or an age discontinuity. Both lap times must be finite. The evidence first
exists when the out-lap row is complete, at `Time(L+1)`. Every other visit
keeps its D2 reason and stays unresolved, including continuous tyres after a
Stint advance, missing or generated out-laps and unknown tyre evidence.

1. `confirmed_changes` counts confirmed changes with `Time(L+1) <= T`.
2. `laps_since_change` is `t - L` for the latest such change, counted from
   its in-lap, and 0 before the first confirmation.

## Track position and nearby rival pit entries

1. `position_gain` is Verstappen's raw position on his exact previous real
   lap t−1 minus his raw position on lap t. It is 0 when either position is
   missing, below 1 or not observed by T.
2. `nearby_rival_pits_2` counts distinct non-teammates whose `PitInTime` is
   in `(T(t−2), T]`, using S2's window and unbounded lower limit for t ≤ 2,
   whose real in-lap has a finite `Time <= T`, and whose position differs
   from Verstappen's by at most two places. Each car's position is the raw
   `Position` of its latest real completed lap with `Time <= entry time`.
   An entry without both positions is excluded and counted in coverage.
   Race-local team membership comes from the roster. Running order includes
   lapped cars, so the filter measures order, not physical track distance.

## Fits and comparison

Fit the logistic regression and MLP from S2 to each 17-input bundle at seed
42, using S2's settings. Scale the two appended inputs with mean and
population standard deviation from the exact frozen 2022–2023 focal keys.
Keep the 15 S2 scaled columns byte-identical. Choose MLP stopping points
and every threshold on 2024 with the S2 rules. Compare each fit with the
frozen S2 fit of the same family on identical 2024 keys: history and traffic
logistic minus focal logistic, history and traffic MLP minus focal MLP. Use
1,000 paired race draws at seed 42 and call intervals spanning zero ties.
Report the S2 timing, coverage and D8 measures. The 2024 results are
development evidence, since the same block chose stopping and thresholds.

Freeze inputs, scalers, cutoff checks and coverage before fitting. Before
fitting, verify the S2 inputs and frozen models against their tracked copies.
