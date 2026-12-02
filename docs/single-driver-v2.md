# Single-driver v2 study plan

Alek selected Max Verstappen at Red Bull for S2 on 2026-12-01. He has 52 usable
races, 88 labelled tyre changes and 2,919 usable laps in the S1 coverage
audit. His Red Bull entries in both 2025 blocks make a later-season
comparison possible. S1's coverage ranking put Pérez first with 91 changes
in 52 races. Pérez has no same-team entry in 2025. The S2 choice uses the
coverage audit and 2025 roster participation. [S1 ranking and coverage](../reports/single-driver-v2/cohort-audit.json) · [Race roster](../manifests/driver-team-v1.csv)

Retain the v1 target and eligibility rules. Predict a tyre change on lap
`t+1` at cutoff `T = Time(t)`. Keep all drivers' causal observations when
deriving features and select target rows by race-specific roster identity.

## Proposed validation for S2

| Race block | Use | S1 coverage or roster participation |
| --- | --- | --- |
| 2022–2023 | Fit all comparators and preprocessing | 33 usable races, 60 labelled changes |
| 2024 | Early stopping and model-specific threshold selection | 19 usable races, 28 labelled changes |
| 2025 rounds 1–12 | Score all six frozen fits together once | 12 Red Bull grid entries before eligibility filtering |
| 2025 rounds 13–24 | Locked v1 test, outside S2 | 12 Red Bull grid entries |

Blocks apply to every driver used by the reference. Assign each entire race
to one block and publish an exact race list and input hashes before fitting.
All comparators are evaluated on identical Verstappen keys in each scoring
block. Fit preprocessing, weights and model priors on 2022–2023 only. Choose
stopping points and thresholds on 2024. Freeze all choices before opening
2025 scores. Record agreement on the v2 protocol before the comparison.
Report which 2025 races and rows pass v1 eligibility when the block is
opened. [S1 per-season coverage](../reports/single-driver-v2/cohort-audit.json) · [Race roster](../manifests/driver-team-v1.csv)

V1's final test was evaluated on 2026-11-26 under its original approval.
That result helped motivate this study. Rounds 1–12 of 2025 supplied v1
validation, so S2 uses them as a historical comparison on a later period.
Keep the v1 reports and freeze record as the original benchmark. Rounds
13–24 remain locked and any evaluation needs separate human approval.
A new untouched final estimate requires unseen eligible races and team agreement.
[V1 test and approval](../reports/test-v1.md) · [Frozen artifacts](../reports/test-v1-freeze.json)

## Initial model comparison

Run one fixed CPU configuration each for train-prevalence constant, all-driver
logistic regression scored on the focal cohort, focal-only logistic regression,
and focal-only MLP with the 15 v1 numerical inputs. Repeat the two focal models
with the teammate block defined below. Fit the reference scaler on all admitted
2022–2023 reference rows and the specialist scalers on admitted 2022–2023 focal rows.
Hold race blocks, labels and scored keys fixed. The original two logistic fits
isolate specialization. Each expanded focal fit is compared to its original
counterpart to estimate the effect of teammate context.
Use the existing unweighted logistic settings and a single MLP with
`[32, 16]` hidden units, dropout `0.2`, BCE, AdamW learning rate `0.001`,
weight decay `0.0001`, batch size 128, seed 42, at most 50 epochs and
patience 8 on 2024 AP. Budget six fits, one seed each. The two expanded fits
use the same settings, with the MLP input size adjusted to the feature order.
Use reserved `configs/v2/`,
`data/processed/v2/`, `runs/v2/` and `reports/single-driver-v2/` paths.
Use explicit config and artifact paths since the v1 experiment runner
writes under fixed v1 locations.

Retain the implemented meanings of the 15 shared inputs. Correct the
special-rule flag in v2 metadata before using rule
subgroup results. It is not among the 15 inputs. Freeze row selection and
data, split, roster, scaler, array and model identities. Require producer
hashes to match before scoring a frozen comparison. Refer to the
[S1 defect reproductions](../reports/single-driver-v2/S1.md#correctness-audit).

## Teammate pit context in S2

Join the race roster to real laps for the full field. At Verstappen's cutoff T,
consider other cars assigned to his team for that race. The comparison roster
includes Liam Lawson and Yuki Tsunoda as Verstappen's teammates in different
races. Append two unscaled binary inputs to the v2 experiment bundle in this
order. [Race roster](../manifests/driver-team-v1.csv)

1. `teammate_pit_2` is 1 if a teammate's `PitInTime` falls in `(T(t−2), T]`
   and that real in-lap has a finite `Time <= T`. Use an unbounded lower
   limit for t ≤ 2 and the existing v1 missing-cutoff rule thereafter.
2. `teammate_history_available` is 1 if at least one teammate has a real lap
   with finite `Time <= T`. With no observed teammate history, both inputs
   are 0. A completed teammate lap without a qualifying entry gives 0 and 1.

These inputs describe observed pit entries. Keep the existing field-wide
`rival_pits_2` input so the new block supplies teammate identity. No lap
filtering or scaling change is needed for either binary input. Use a separate
experiment artifact and explicit feature order for the 17-column variants.
Check lower and upper time boundaries, future or generated in-laps,
other teams, unavailable teammate history and truncated field prefixes.
Freeze both expanded models and their 2024 thresholds together with the four
baseline fits before opening 2025 scores. Any later model choice using the
2025 results makes reuse of that evaluation block exploratory follow-up.

## Feature availability

| Candidate | Source and clock | Known at cutoff and missing rule | Intended value |
| --- | --- | --- | --- |
| Own tyre, pace and stint | Raw completed lap fields at `Time(t)` | Retain v1 fill/accuracy rules for the baseline. For a tyre-change counter, require an observed exit and corroborating tyre evidence by T. Track unresolved visits separately | Measure wear, pace loss and stop history |
| Field-relative pace and position change | Completed field laps and current `Position` at `Time ≤ T` | Same timestamp boundary as the existing median. Difference against the driver's earlier observed position. Mask unobserved delta | Detect undercut pressure and position changes |
| Teammate and rival pit entries | Race roster plus raw pit-in times and completed in-laps | Apply the fixed S2 block above. The existing field-wide count remains in both variants | Identify responses to a teammate's stop |
| Gap, lapped status and pit window | Crossing times, lap counts and current order at T | Current crossing proxies use fixed lap numbers and a 60 s cap/default. Test latest completed lap and lap deficit, with an explicit missing flag, before interpreting a gap as physical proximity. Estimate pit loss from earlier races only | Estimate rejoin traffic and viable stop windows |
| SC/VSC and race phase | Lap status, session-time track status and lap-count updates | Use updates with timestamp ≤ T. Leave unobserved state explicitly missing until the first usable update. Verify alignment with lap T | Measure neutralization and distance remaining |
| Circuit and known tyre rules | Pre-race event metadata and published rule notes | Map circuit by event. Use rules whose announcement precedes T and flag unknown rule provenance separately | Capture track and regulatory differences |
| Weather, live intervals and telemetry | Additional timestamped streams outside data-v1 | Require a documented clock conversion and as-of join. Leave deferred until acquired and verified | Measure grip, nearby traffic and pace degradation |

Team strategy intentions and future observations are unavailable. For each
addition define its clock, nominal availability and missing rule before fitting.
Check full-field truncation on representative cutoffs and fit any learned
transforms on 2022–2023 only. Use the same frozen evaluation rows across S2 models.

## Alert and timing measures

Report coverage, prevalence, AP, precision, recall and F1. Choose each
threshold by maximum 2024 lap F1, breaking ties toward the larger threshold.
Freeze it for the 2025 comparison. Report v1's asymmetric k=1 and k=2 event metrics as
continuity references, with paired 95% race-bootstrap intervals (1,000
draws, seed 42). Give raw denominators and undefined groups.

For the additional episode metric, emit one alert on the first scored lap
at or above the frozen threshold in each contiguous above-threshold run.
A below-threshold or missing lap ends the run. The alert's forecast lap is
`a+1`, where `a` is the lap of emission. For a D2 positive at `t*`, use
`p=t*+1` as the observed stop lap. Process true stops in increasing order
within each race, matching the oldest unused alert whose forecast lap is
in `[p-2, p+1]`. Commit each pairing once its window is available in the
offline scoring pass. Each stop and alert can be used once. The emitted
alert timestamp always comes from the forward pass. Report signed error
`(a+1)-p` (negative early, zero on time, positive late) and absolute
lap error for matched episodes, the numbers of detected and missed stops,
and unmatched alerts per focal race. Report matches at offsets −1 and 0 as
the primary timely detection count. Late matches and two-lap-early matches
get their own counts. Also report omissions that censor possible alerts.
Test overlaps, consecutive alarms and stops, gaps, no-alarm races, and
race-boundary resets before scoring real predictions.
