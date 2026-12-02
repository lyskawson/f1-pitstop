TASK S3 — Verstappen tyre-change history and nearby rival pit context

Read AGENTS.md, PROJECT_STATE.md, the handoff, decisions and contracts. Read
the S2 protocol, report and tracked evidence in reports/single-driver-v2/.
Verify live Git, PR state and the accepted data-v1 snapshot before editing.
Reuse the prepared `codex/s3-verstappen-context` branch if present. Otherwise
create it from updated main if S2 is merged, or from the locally accepted
`codex/s2-verstappen` head while publication is pending. Record that base
commit and leave S2 available for publication.
After S2 merges, rebase only the S3 commits onto main, repeat the affected
checks and open the S3 PR. Work offline for data processing and tests.

S2 left specialization and both teammate ablations unresolved on historical
AP and F1. The focal MLP had the highest historical AP and zero matched alert
episodes. Each teammate variant detected one timely stop. Use the same
Max Verstappen / Red Bull cohort and the same race-specific full field.
Treat 2024 as a development block and the 2025 evidence as prior analysis.
Predict a tyre change on lap t+1 using data known at Verstappen's lap-end T.

## Feature blocks

1. Audit past pit visits on the 2022–2023 fitting block. Specify when
   the raw in-lap and exact out-lap plus corroborating tyre measurements
   first support a past tyre change. Keep an unresolved visit separate.
   Review the S1 penalty-transit examples and include a reproducible
   case where Stint advances before an actual tyre change is established.
2. **Own stop history.** Append confirmed tyre-change count and elapsed
   laps since the latest confirmed change. Use zero for both before the
   first confirmation, and measure elapsed laps from the confirmed in-lap.
   A change enters history only when its real out-lap and corroborating
   evidence have finished by T. Test missing and generated successors,
   delayed observation, penalty transits and race/driver resets.
3. **Track position and nearby rival pits.** Append position gained since
   Verstappen's exact previous lap (previous position minus current
   position, zero if either valid position is unavailable) and the number
   of distinct non-teammates within two positions of Verstappen when they
   entered the pits in the existing two-lap time window. Determine each
   driver's position from the latest real completed lap at or before that
   entry time. Count a visit only after the rival in-lap has finished by T.
   Use the race roster for team membership and the S2 window boundaries.
   Exclude candidates whose position at entry is unavailable and report
   their coverage. The position filter measures proximity in running order.
   Test future, generated and out-of-window entries, teammate exclusion,
   missing observations, position changes, lapped cars and race resets.
4. Preserve the S2 features, targets and scored keys in both variants.
   Freeze feature definitions before fitting, and repeat the 200 seeded
   real full-field cutoff checks across both feature blocks. Fit any new
   scaling on the exact frozen training keys and verify array alignment.

## Training, reporting and acceptance

- Fit four new CPU models at seed 42: apply each block separately to the
  S2 15-input focal logistic regression and MLP. Keep the S2 optimizer,
  settings and timing definitions. Fit on 2022–2023. Choose stopping points
  and thresholds on 2024 using the S2 rules. Compare each variant with its
  corresponding frozen S2 prediction scores on the same 2024 keys. Use
  the 2024 results as development evidence. Use the existing 2025 report
  for context and keep new scoring in S3 within the 2024 block.
- Report paired race-bootstrap AP and F1 intervals, timely detections,
  misses, false alarms per race and signed/absolute lap errors. Include
  per-race counts, feature coverage and a few representative alert cases.
  Apply the D8 leakage check before reporting. Summarize the trade-offs
  in a short section suitable for the shared report. Record what the team
  would need to decide before a genuinely unseen evaluation.
- Start with a short CPU smoke fit and record elapsed time and memory use
  where available. Save the frozen config, inputs and fit hashes, exact
  coverage, cutoff checks and aggregate evidence under
  `reports/single-driver-v2/`. Use separate S3 config, processed and run
  paths. Allowed changes are the S3 experiment, focused tests and those
  configs, reports and handoff files. Keep the v1 and S2 artifacts intact.
- Run offline pytest, Ruff lint/format, CLI help and `git diff --check`.
  With the established macOS LightGBM issue, use `OMP_NUM_THREADS=1` for
  the full local test run and record it. Open one scoped S3 PR, observe CI
  and update PROJECT_STATE.md with real checks, refs and the next prompt.

If measured runtime or memory makes a later run impractical on this
machine, use the [compute handoff](../HANDOFF.md#compute-handoff). Save
completed work before transferring the remaining run.
