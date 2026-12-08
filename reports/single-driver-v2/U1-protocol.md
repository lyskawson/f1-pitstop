Status: AGREED

# U1 · Protocol for an unseen Verstappen evaluation

This proposal prepares the five decisions listed in
[S3](S3.md#before-a-genuinely-unseen-evaluation). It makes none of them.
All three teammates have equal authority. The protocol stays PROPOSED until
the orchestrator records their agreement in `PROJECT_STATE.md` and a later
task freezes it. U1 fitted, scored and downloaded nothing. It used only
tracked 2022–2025 evidence and no 2026 information.

**Amendment 2026-12-08 (arkregiel, team member).** The unseen block is
**2025 rounds 13–24, the existing locked v1 test split**, not 2026. 2026 is
out of scope: its power-unit regulations changed, and the comparison
belongs to the 2022–2025 data on which every model so far was built. The
S2/S3 models were never scored on these rounds, so the block is unseen for
experiment 2, and it allows a same-race comparison with the v1 test.
Sections below follow this amendment; the 2026 acquisition plan is
withdrawn.

The target, cutoff and cohort stay those of S2 and S3: a D2 tyre change on
lap t+1 for Max Verstappen at Red Bull, predicted at `T = Time(t)` from the
full causal field. [S2 protocol](S2-protocol.md) · [S3 protocol](S3-protocol.md)

## Why the period must be new

| Block | Earlier use | Status for experiment 2 |
| --- | --- | --- |
| 2022–2023 | S2/S3 fitting and scalers | Training |
| 2024 | S2/S3 MLP stopping and every threshold; the S3 comparison | Selection ([S3](S3.md#2024-development-comparison)) |
| 2025 rounds 1–12 | v1 validation; S2 historical comparison | Seen ([S2](S2.md#historical-six-model-comparison)) |
| 2025 rounds 13–24 | v1 locked test, v1 models scored once on 2026-11-26 | **Experiment 2 test.** No S2/S3 model was scored here. Stays locked until gate e ([test-v1](../test-v1.md), [freeze](../test-v1-freeze.json)) |
| 2026 | None | Out of scope (amendment above) |

The block is already in data-v1 ([data-v1 release](https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1)),
so no acquisition is needed. Residual risk: the v1 test results on these
races were seen and motivated the specialist study. The design never used
Verstappen's outcomes on them, and the report must state this. Choosing a
candidate from the 2024 results below makes 2024 selection evidence too.

## 1. Primary measure and multiplicity

| Option | For | Against |
| --- | --- | --- |
| A. AP difference | Threshold-free, the v1 primary measure | Did not track alert utility. The S2 focal MLP had the highest 2025 AP (0.207) and zero matched episodes ([S2](S2.md#one-to-one-alert-timing)). All seven S2/S3 ΔAP intervals contain zero ([S2](S2.md#paired-race-bootstrap), [S3](S3.md#paired-race-bootstrap)) |
| B. Lap F1 difference | Uses the frozen threshold | Counts laps, not stops. Same unresolved intervals |
| C. Timely detections under a false-alarm limit | Measures what an alert is for: a forecast of the stop lap or one lap before it. Already defined and fixture-tested in S2 ([study plan](../../docs/single-driver-v2.md#alert-and-timing-measures)) | Few events per season. A new paired statistic needs code |

**Recommendation: C.**

- **Primary statistic:** timely rate = timely matches (offset −1 or 0 in the
  S2 one-to-one episode matching) / labelled changes, pooled over the races
  of a draw, at each model's frozen threshold.
- **False-alarm limit:** at most **0.5 unmatched alerts per eligible race**
  for the candidate. Recorded values: traffic logistic 2 in 19 races on 2024
  (0.105 per race), trained S2 models 0.125–0.500 per race on 2025 rounds
  1–12 ([S3 timing](S3.md#one-to-one-alert-timing), [S2 timing](S2.md#one-to-one-alert-timing)).
  The limit equals the worst recorded trained model.
- **Comparisons (two):** candidate minus S2 focal logistic (primary),
  candidate minus all-driver logistic (secondary). The constant is a
  descriptive floor outside the count.
- **Bootstrap:** 1,000 paired race draws, seed 42, percentile intervals, as in
  [S2](S2-protocol.md). A draw with zero labelled changes leaves the rate
  undefined. It is omitted and counted, following the existing
  `omit_per_metric` handling in `src/pitstop/metrics.py`.
- **Correction:** Bonferroni for two comparisons. Each uses a **97.5%**
  percentile interval (two-sided α = 0.025).

| Outcome per comparison | Rule |
| --- | --- |
| Success | Lower bound of the 97.5% interval strictly above 0, candidate false alarms ≤ 0.5 per race, no D8 alarm |
| Tie | Interval contains 0, including an exact 0 bound as seen in S2 (`[0.000, +0.211]`), and false alarms within the limit |
| Failure | Upper bound below 0, or candidate false alarms above 0.5 per race |
| Halt | Any AP or F1 above 0.6 triggers the D8 leakage audit before any report ([D8](../../docs/decisions.md)) |

Secondary measures are descriptive with 95% intervals and decide nothing:
AP, lap F1, k=1/k=2 event metrics, detected and missed stops, false alarms
per race, early (−2) and late (+1) matches, and signed and absolute lap
error, all as reported in S2/S3.

**Power.** A tie is the likely result. On 2024 the traffic logistic had 7
timely detections against 3 for the focal logistic among 28 changes
([S3](S3.md#one-to-one-alert-timing)), a difference of 4/28 on the block that
chose its threshold. On 2025 rounds 1–12 no S2 model exceeded one timely
detection among 15 changes ([S2](S2.md#one-to-one-alert-timing)). Paired lap-F1
intervals were 0.02–0.29 wide at 15–28 changes
([S2](S2.md#paired-race-bootstrap), [S3](S3.md#paired-race-bootstrap)).
A tie must be reported as a tie, not as weak support.

## 2. Candidate and comparators

2024 development evidence ([S3](S3.md#2024-development-comparison)):

| Option | Evidence on 2024 (19 races, 28 changes) | Trade-off |
| --- | --- | --- |
| Traffic logistic | Timely 7, detected 9, false alarms 2, mean absolute error 0.33 laps, AP 0.169, lap F1 0.311 | Leads on the proposed primary measure. No epoch choice. Same family as the focal logistic |
| Traffic MLP | Timely 7, detected 9, false alarms 1, mean absolute error 0.44, AP 0.176, lap F1 0.326 | Same timely count, one fewer false alarm. Has a stopping epoch (16) and seed dependence |
| S2 focal MLP | Timely 3, AP 0.195 (best) | Best AP on 2024 and 2025, zero matched episodes on 2025 ([S2](S2.md#one-to-one-alert-timing)) |
| History variants | Timely 2–3 | Almost identical to the S2 inputs (82 of 1,873 training laps differ, [S3](S3.md#feature-coverage)) |

**Recommendation: traffic logistic regression** (`traffic_logreg`) as the
single candidate. The traffic models tie on timely detections. The logistic
pairs with the frozen S2 focal logistic within one model family, so the
primary comparison isolates the two traffic inputs. It has no epoch count to
freeze. **Comparators:** S2 focal logistic (`focal_logreg`) and all-driver
logistic (`all_driver_logreg`).

Caveats to record with the choice:

- It was chosen on 2024, which also set its threshold. 2024 is selection
  evidence.
- The traffic threshold (0.268) is higher than the focal logistic's (0.177).
  Part of the 2024 timing gain may come from a later threshold crossing,
  not from the inputs ([S3](S3.md#per-race-episodes)).
- The traffic inputs were never scored on 2025 rounds 1–12. No further
  scoring of seen blocks is proposed, since it could only add selection.

## 3. Fit and threshold

| Option | For | Against |
| --- | --- | --- |
| A. Keep the frozen fits | Each threshold was chosen on 2024, a block not used for fitting. Hashes already recorded | Models omit 2024 data, one season before the test block |
| B. Refit on 2022–2024, reuse the 2024 thresholds | Uses more recent data | The threshold would sit on a model trained on 2024. Its calibration on unseen data is unknown |
| C. Refit on 2022–2024, set a threshold from the 2024 alert rate | Keeps the alert frequency | In-sample threshold, same problem as B. New untested procedure |
| D. Add 2025 to fitting | More data | Rounds 13–24 are locked. Rounds 1–12 alone add little and reuse a seen block |

**Recommendation: A.** Freeze, without refitting:

| Model | Threshold (exact) | Model file SHA-256 | Source |
| --- | --- | --- | --- |
| Traffic logistic | 0.26828789710998535 | `b76ecc67c957e2ce16e96505f2b9c33d0caaa1827949fdd33d290c6b81bb0171` | [S3-models.json](S3-models.json) `traffic_logreg` |
| Focal logistic | 0.17746342718601227 | `d09b3e8190f2dc015cabaadecf4512cc9c07e9703de85dde10c53a0405beb0e5` | [S2-models.json](S2-models.json) |
| All-driver logistic | 0.17519846558570862 | `de7ac77887a6141c32b61f3889035dd67ec94478449a2e60321f0a2e367c9555` | [S2-models.json](S2-models.json) |

The freeze task copies every model, threshold, config, scaler and input
bundle hash from those records into one freeze file, together with the code
SHA and the SHA-256 of this protocol. No threshold uses test data. Scaling
stays the frozen 2022–2023 recipes ([S3 inputs](S3-inputs.json)).

**Frozen values (U2, 2026-12-08).** The original S2/S3 artifacts were never
shared, so U2 regenerated them offline with unchanged S2 code. All inputs
matched byte for byte; refitted weights differ by floating-point noise, with
identical counts and thresholds, AP and F1 equal at three decimals
([U2 reproduction](U2-reproduction.json)). The frozen thresholds are the
reproduced values recorded in [U2-freeze.json](U2-freeze.json). The table
above keeps the original S2/S3 values as history.

| Model | Frozen threshold (exact, reproduced) | Model file SHA-256 |
| --- | --- | --- |
| Traffic logistic | 0.26827672123908997 | `2f31e4ea038d9a1a89998197ba0181770a9d8744d19c29e8ce2804fa626cf4ab` |
| Focal logistic | 0.17744383215904236 | `3b80602f9311308d0535c1229527eb02e4ab6148719cf8e0700da5665a892fef` |
| All-driver logistic | 0.17519813776016235 | `4bfd65f38a669ebcdb7407c0e5f2ccc1dfafe27e42f7140515394b744c2efe15` |

## 4. Test block and eligibility

**Race list.** The 12 races assigned to `test` in
[splits.json](../../manifests/splits.json) (2025 rounds 13–24), unchanged.
Verstappen has a Red Bull grid entry in all 12 ([study plan](../../docs/single-driver-v2.md#proposed-validation-for-s2)).

**Per-race eligibility.** Apply the existing D3 and D2 rules inside the
frozen scoring run: exclude wet and red-flag races, pairs with gaps over
three laps or over 10% missing Compound/TyreLife, then omit undefined labels
([D2](../../docs/decisions.md#d2--label), [D3](../../docs/decisions.md#d3--data-scope)).
The v1 test retained 11 races for the whole field ([test-v1](../test-v1.md)).
Special-rule races (Qatar 2025) stay in, flagged and reported separately.

**Estimate, not a measurement.** Earlier blocks kept 0.67–0.76 of
Verstappen's grid entries and had 1.69–1.88 changes per eligible race
([cohort-audit.json](cohort-audit.json), [S2](S2.md#historical-six-model-comparison)).
For 12 entries, capped by the 11 races v1 retained, expect about 8–11
eligible races and 14–21 labelled changes. This is close to the S2 historical
block (8 races, 15 changes), so intervals will be wide.

**No minimum and no extension.** The block is fixed and is scored once
whatever its size. The run records the eligible races, scored laps and
labelled changes before scoring and reports them. Nothing is added,
removed or re-scored after the counts are seen.

## 5. Unresolved continuous-tyre visits

| Option | For | Against |
| --- | --- | --- |
| A. Keep D2 omission and the S3 history rule | Consistent with all earlier blocks and labels. Already implemented | Omitted rows break alert runs and can censor alerts ([S2](S2.md#historical-six-model-comparison)) |
| B. Label them negative | Keeps rows | Some hide real changes, for example neutralized restarts with continuing ages ([S3](S3.md#when-a-past-pit-visit-becomes-a-confirmed-tyre-change)). D2 forbids it without an exact confirmation |
| C. Label them positive | Keeps rows | Includes penalty transits, which D2 classifies as no tyre change |
| D. External confirmation | Would resolve visits | No tyre-set source exists in the data ([cohort audit](cohort-audit.md#inputs-and-reproduction)) |

**Recommendation: A.** Unresolved visits, including restarts, have no label
and never enter `confirmed_changes`. Report their number, the omitted rows,
the alert runs they break, and alerts whose forecast falls within two laps
of an unresolved visit. The last two counts need code (see below).

## Gates

Scoring never happens before gate b.

| Gate | Recorded | Sign-off |
| --- | --- | --- |
| a. Agreement | Decisions 1–5, with amendments, in `PROJECT_STATE.md` | All three teammates, recorded by the orchestrator |
| b. Freeze | Freeze JSON: candidate, comparators, model/threshold/config/scaler/input hashes, code SHA, protocol SHA-256. Committed before the test runner is built | Orchestrator after re-verifying hashes. Merged PR |
| c. Data | The existing data-v1 snapshot, verified against its manifest | `verify-data` output |
| d. Runner check | The frozen scoring code, tested on fixtures and non-test blocks only | Merged code PR |
| e. Single scoring run | Explicit human approval file for the locked test (D4), like the v1 test freeze. One run of the frozen script | Human approval. Orchestrator runs or verifies |
| f. Reporting | Outcome per the table in section 1, every measure, eligibility counts, omissions, deviations | Orchestrator, then team review |

**Residual contamination risk.** The team has seen the v1 test results on
these races. The freeze rationale may cite only 2022–2024 and 2025 rounds
1–12 evidence. Any amendment after gate b invalidates the evaluation as
unseen. The report must state this risk.

## Code work this protocol needs (separate future tasks)

- A paired bootstrap for the timely rate with a configurable 97.5% level.
  `paired_bootstrap` covers AP, F1 and event measures at a fixed 95% level
  (`src/pitstop/metrics.py`).
- A test runner for 2025 rounds 13–24 with the frozen models, a single-run
  lock, a D4 approval check and the unresolved-visit counts. S2 hard-codes
  its 2025 rounds 1–12 block (`src/pitstop/s2_data.py`).
