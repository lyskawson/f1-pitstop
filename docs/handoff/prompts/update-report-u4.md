TASK — Add the experiment 2 test result to the shared report

Follow the general rules of the [report brief](update-report.md): Polish
narrative, the existing template and five chapters, results only from
tracked files, technical provenance kept in maintenance files, build and
inspect the PDF, and publish to the report remote under the standing
authorization.

Start from `PROJECT_STATE.md`. The report main was `3ae6c621441a8168d34c2634f4fef25bbeddfe45`,
which covers application `eaa4cd8` (S1–S3). Verify the live report remote
and integrate teammates' edits before writing. Resolve accepted
application main once and read files at that SHA.

## What to add

Use [U1-protocol.md](../../reports/single-driver-v2/U1-protocol.md),
[U2-freeze.json](../../reports/single-driver-v2/U2-freeze.json),
[U2-reproduction.json](../../reports/single-driver-v2/U2-reproduction.json),
[U3.md](../../reports/single-driver-v2/U3.md), [U4.md](../../reports/single-driver-v2/U4.md)
and [U4-test.json](../../reports/single-driver-v2/U4-test.json). Do not
re-run anything.

- **Methods:** explain briefly how the final evaluation was planned: the
  candidate (logistic regression with track-position and nearby rival pit
  inputs), the two comparators, the frozen 2024 thresholds, the primary
  measure (share of stops forecast on time with at most 0.5 false alarms
  per race), the paired race bootstrap with 97.5% intervals for two
  comparisons, and the success/tie/failure rules fixed before scoring.
  Say that the models were reproduced from the saved code with identical
  inputs and counts and frozen before the test.
- **Results:** a new section for the experiment 2 test on 2025 rounds
  13–24. Report 11 eligible races, 660 laps and 16 changes; the timely
  counts (3, 3 and 1 of 16), both ties with their intervals, false alarms
  per race, detected, missed and late stops, AP with intervals, and Qatar
  2025 separately. Keep the 2024 rule check out of the evidence: it is
  only a code-path check.
- **Discussion and conclusions:** update the abstract and conclusions. The
  full-field context did not give a measurable improvement over the
  simpler Verstappen model on unseen races. With 16 changes the intervals
  are wide, so this is a tie, not proof of no effect. The 2024 advantage
  did not carry over. State the residual risk once: the team had seen the
  v1 test results on these races before the study, though the experiment 2
  models were never scored on them. Mention that one teammate signed the
  test approval.
- Remove limitations that are now resolved, for example the "unseen
  evaluation not yet done" item. Keep experiment 1 unchanged.

## Finish

Update report-state.json, the evidence map and provenance to the exact
application SHA and files used. Build the PDF, inspect every page,
produce the source ZIP, commit and push to the report remote. Return the
report commit, the covered application commit, PDF/ZIP paths, page count,
build and visual results, and the remaining gaps. Do not change the
application repository except PROJECT_STATE.md on a branch, if asked.
