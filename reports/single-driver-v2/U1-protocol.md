Status: PROPOSED

# U1 · Protocol for an unseen Verstappen evaluation

This proposal prepares the five decisions listed in
[S3](S3.md#before-a-genuinely-unseen-evaluation). It makes none of them.
All three teammates have equal authority. The protocol stays PROPOSED until
the orchestrator records their agreement in `PROJECT_STATE.md` and a later
task freezes it. U1 fitted, scored and downloaded nothing. It used only
tracked 2022–2025 evidence and no 2026 information.

The target, cutoff and cohort stay those of S2 and S3: a D2 tyre change on
lap t+1 for Max Verstappen at Red Bull, predicted at `T = Time(t)` from the
full causal field. [S2 protocol](S2-protocol.md) · [S3 protocol](S3-protocol.md)

## Why the period must be new

| Block | Earlier use | Status for experiment 2 |
| --- | --- | --- |
| 2022–2023 | S2/S3 fitting and scalers | Training |
| 2024 | S2/S3 MLP stopping and every threshold; the S3 comparison | Selection ([S3](S3.md#2024-development-comparison)) |
| 2025 rounds 1–12 | v1 validation; S2 historical comparison | Seen ([S2](S2.md#historical-six-model-comparison)) |
| 2025 rounds 13–24 | v1 locked test, scored once on 2026-11-26 | Seen. Stays locked ([test-v1](../test-v1.md), [freeze](../test-v1-freeze.json)) |
| 2026 | None. D3: "an optional bonus test only, never used for training or tuning" | Only clean candidate ([decisions D3](../../docs/decisions.md#d3--data-scope)) |

data-v1 ends at 2025 ([data-v1 release](https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1)).
Choosing a candidate from the 2024 results below makes 2024 selection
evidence for this protocol as well.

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
| A. Keep the frozen fits | Each threshold was chosen on 2024, a block not used for fitting. Hashes already recorded | Models omit 2024 data and are two seasons older than 2026 |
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
SHA and the SHA-256 of this protocol. No threshold uses 2026 data. Scaling
stays the frozen 2022–2023 recipes ([S3 inputs](S3-inputs.json)).

## 4. Unseen period and eligibility

**Race list rule.** Every 2026 Race session (no sprints, D3) in the sourced
schedule, by FastF1 raced-round numbering, which S1 found to differ from
announced numbering after cancellations ([S1](S1.md#correctness-audit)).
Join to the roster by season and round. Cancelled events never enter the
list and are recorded. The whole season is one block, assigned before any
outcome is read.

**Per-race eligibility.**

1. *Roster (metadata only, human, gate d):* Verstappen has a Red Bull starting
   grid entry in a newer versioned F1DB release. Only those rounds are
   candidates.
2. *D3 and D2 (inside the frozen scoring run, gate e):* exclude wet and
   red-flag races, pairs with gaps over three laps or over 10% missing
   Compound/TyreLife, then omit undefined labels ([D2](../../docs/decisions.md#d2--label),
   [D3](../../docs/decisions.md#d3--data-scope)). Special-rule races stay in,
   flagged from rule announcements that precede the race, and are reported
   separately.

**Estimate, not a measurement.** N is the number of Verstappen Red Bull grid
entries that the 2026 roster will show. It is unknown.

| Recorded block | Eligible / grid entries | Changes per eligible race | Source |
| --- | --- | --- | --- |
| 2022–2024 | 52/68 = 0.76 | 88/52 = 1.69 | [cohort-audit.json](cohort-audit.json) Verstappen `seasons` |
| 2025 rounds 1–12 | 8/12 = 0.67 | 15/8 = 1.88 | [S2](S2.md#historical-six-model-comparison) |

Expected eligible races ≈ 0.67N–0.76N, expected changes ≈ 1.1N–1.4N. For
illustration only, N = 24 (his 2024 grid entries, [cohort-audit.json](cohort-audit.json))
gives about 16–18 races and 27–35 changes. Single recorded seasons ranged
from 16 to 19 eligible races and 28 to 30 changes.

**Minimum to proceed: at least 12 eligible races and 20 labelled changes.**
This lies between the S2 historical block (8 races, 15 changes, very wide
intervals) and the 2024 block (19 races, 28 changes).

**Stop rule, fixed now.** The scoring script first counts eligible races and
labelled changes and halts before loading any model if a minimum is not met.
Then nothing is scored. 2026 is pooled with 2027 under the same frozen
protocol and scored once when the pooled block meets the minimum. There is
no interim look at 2026 alone and no other extension decided after seeing
counts.

**Unsuitability checks (gate d, sourced documents only).**

| Finding | Consequence |
| --- | --- |
| Fewer than 12 Verstappen Red Bull grid entries | Stop at gate d. Apply the pooling rule |
| Mid-season team change | Only Red Bull rounds count |
| Dry compounds outside SOFT/MEDIUM/HARD, or a changed two-compound or mandatory-stop rule | A frozen input (`compound_*`, `mandatory_done`, `stops_done`) loses its meaning. Stop. A new study is needed |
| Changed pit-lane or stop procedures that alter in-lap/out-lap evidence | D2 labels may change meaning. Stop and review D2 |
| Car or power-unit rules changed, input definitions intact | Proceed. Report as transfer under changed regulations |
| FastF1 fields missing or changed for 2026 | Stop. Separate code task |
| Race-specific tyre rules announced before the race | Keep, flag and report separately (D3) |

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
of an unresolved visit. The last two counts need code (see the acquisition
plan).

## Gates

Scoring never happens before gate b.

| Gate | Recorded | Sign-off |
| --- | --- | --- |
| a. Agreement | Decisions 1–5, with amendments, in `PROJECT_STATE.md` | All three teammates, recorded by the orchestrator |
| b. Freeze | Freeze JSON: candidate, comparators, model/threshold/config/scaler/input hashes, code SHA, protocol SHA-256. Committed before any 2026 acquisition | Orchestrator after re-verifying hashes. Merged PR |
| c. Acquisition | New snapshot, SHA-256 manifest, versioned release ([U-acquire-2026](../../docs/handoff/prompts/U-acquire-2026.md)) | The human downloader. `verify-data` output |
| d. Roster eligibility | Newer F1DB release and hash, Verstappen Red Bull rounds, unsuitability checklist. No laps or results read | A teammate other than the downloader, recorded by the orchestrator |
| e. Single scoring run | Explicit human approval file, like the v1 test freeze. One run of the frozen script: count gate, then scoring | Human approval. Orchestrator runs or verifies |
| f. Reporting | Outcome per the table in section 1, every measure, eligibility counts, omissions, deviations | Orchestrator, then team review |

**Residual contamination risk.** Teammates may already know how the 2026
season went. The freeze rationale may cite only tracked 2022–2025 evidence.
Any amendment after gate b invalidates the evaluation as unseen. The report
must state this risk.

## Code work this protocol needs (separate future tasks)

- A paired bootstrap for the timely rate with a configurable 97.5% level.
  `paired_bootstrap` covers AP, F1 and event measures at a fixed 95% level
  (`src/pitstop/metrics.py`).
- A U-runner for 2026 with the count gate, a single-run lock and the
  unresolved-visit counts. S2 hard-codes the 2025 blocks (`src/pitstop/s2_data.py`).
- Acquisition and roster changes listed in the acquisition brief.
