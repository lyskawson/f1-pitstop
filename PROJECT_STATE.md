# Project state

Updated on 2026-12-01. Read on startup, verify live Git and PRs, and update
this file in each task PR before returning control or handing off work.

## Human direction

- All three human teammates have equal decision authority.
- Investigate one driver in one team from training coverage, with causal context
  from the full field. Keep the next-lap tyre-change target for the first
  controlled comparison.
- Alek selected Max Verstappen at Red Bull on 2026-12-01 to make a later-season
  comparison possible.
- Report detected stops, false alarms and timing error alongside ranking metrics.

## Verified checkpoint

- [Application repository](https://github.com/lyskawson/f1-pitstop).
  Live main at S1 review was `ca490e9b968b4d8c831f726ccb10f9cbc66ff51e`
  (PR #26), with only S1 PR #27 open.
  [Passed main CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46731057714)
- Latest dashboard change was T13a (PR #25),
  `f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76`.
- V1 includes the offline data pipeline, six models, tuning, the completed
  final test, demo pack and three dashboard views. Its final test was used
  on 2026-11-26. Preserve the [freeze record](reports/test-v1-freeze.json),
  [validation report](reports/validation-v1.md), [test report](reports/test-v1.md)
  and versioned [data](https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1)
  and [runs](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v1).

## S1 audit

- Branch `codex/single-driver-audit-state`. The orchestrator reproduced the
  tracked audit exactly and passed local acceptance on the reviewed PR head
  `1c4be96defd6b6b0d013a37fc2bced03cd446ec1`. The Verstappen card at
  `ea451a47986a683bcd49b14374260d12cae8be23` passed Linux CI. GitHub showed
  PR #27 open and mergeable, with human review and merge pending. S1
  technical acceptance is complete. See the PR checks for the current head.
  [PR #27](https://github.com/lyskawson/f1-pitstop/pull/27) ·
  [Verstappen card CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46745722609) ·
  [Current PR checks](https://github.com/lyskawson/f1-pitstop/pull/27/checks)
- Verified data-v1 at `data/raw/v1/` (92 races, 101,290 rows). The versioned
  F1DB starting-grid projection covers all raw race/car keys. Training
  selection uses the existing D2/D3 rules and keeps the full field for
  context. The `sergio-perez` / `red-bull` recommendation has 2,837 usable
  rows, 52 races and 91 labelled changes. No same-team grid entry in 2025.
  [Cohort audit](reports/single-driver-v2/cohort-audit.md)
- Passed offline locked sync, snapshot and roster verification, all 200
  sampled real-data cutoffs, Ruff lint/format, CLI help and 370 tests
  with `OMP_NUM_THREADS=1`. Default full-suite macOS run exited 139 on
  the existing LightGBM sequence. Its isolated case passed, as did
  uncapped Linux baseline CI. [Exact checks](reports/single-driver-v2/S1.md#acceptance-checks)
- Confirmed issues for v2 are the misplaced Qatar 2023 rule flag, a
  prediction input-hash guard gap and the interpretation of Stint
  transitions as tyre stops. Timestamped weather/true intervals and
  exact tyre-set confirmations are absent. [Audit and reproductions](reports/single-driver-v2/S1.md)

## Decisions and open work

- At Alek's request, use larger task cards with grouped, related deliverables.
  [S2](docs/single-driver-v2.md) combines the four baseline configurations and
  two teammate-pit variants. The selected cohort has 52 usable races, 88
  labelled changes and 2,919 usable laps in 2022–2024 and 24 Red Bull grid
  entries in 2025. Fit on 2022–2023 and choose stopping points and thresholds
  on 2024. Score all six frozen fits on 2025 rounds 1–12, a historical block
  used for v1 validation. Record team agreement before opening its scores.
- Separate v2 artifacts from the frozen v1 outputs. Fix v2 rule metadata and
  bind prediction inputs to their producing hashes. Keep target eligibility
  fixed for the initial comparison.
- Rounds 13–24 of 2025 remain the locked v1 test and require explicit human
  approval for any evaluation. An untouched final estimate requires unseen
  eligible races and a team decision.
- The [shared report](https://github.com/lyskawson/f1-pitstop-report) submodule
  is at `ee556297d97b80db27220276171d3eb08082c331`. It covers v1. Reconcile
  teammates' edits before integrating v2 results. Deployment remains
  unverified.

## Next handoff

The next executor brief is
[docs/handoff/prompts/S2-specialist-baseline.md](docs/handoff/prompts/S2-specialist-baseline.md).
Use the separate branch `codex/s2-verstappen`. S2 may start from the green
S1 revision while its PR awaits human review. After S1 merges, move only S2
commits onto updated main before opening the S2 PR. S2 ownership is pending.

```text
Work in the current f1-pitstop checkout on codex/s2-verstappen. Read AGENTS.md,
PROJECT_STATE.md and docs/handoff/HANDOFF.md, then execute
docs/handoff/prompts/S2-specialist-baseline.md with the verified snapshot at
data/raw/v1. Begin local S2 work while PR #27 awaits merge. The selected cohort
is Max Verstappen at Red Bull.
```
