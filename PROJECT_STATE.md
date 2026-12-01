# Project state

Updated on 2026-12-01. Read on startup, verify live Git and PRs, and update
this file in each task PR before returning control or handing off work.

## Human direction

- All three human teammates have equal decision authority.
- Investigate one driver in one team from training coverage, with causal context
  from the full field. Keep the next-lap tyre-change target for the first
  controlled comparison.
- Report detected stops, false alarms and timing error alongside ranking metrics.

## Verified checkpoint

- [Application repository](https://github.com/lyskawson/f1-pitstop).
  Live main at S1 startup was `ca490e9b968b4d8c831f726ccb10f9cbc66ff51e`
  (PR #26), with no open PRs.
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

- Branch `codex/single-driver-audit-state`, based on Alek's preparation
  commit `cb22ad1c39b83eb2ac2efbcb275b58cff1fbf1fa`. The S1 executor
  completed the audit and opened the task PR for team acceptance.
  The audited code revision `0797a0ee720f42211b82d1357f3568d78ff76efb`
  passed Linux CI. See the PR checks for the current head.
  [PR #27](https://github.com/lyskawson/f1-pitstop/pull/27) ·
  [Audited revision CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46741896700) ·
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

- [S2 plan](docs/single-driver-v2.md) proposes 2022 fitting, 2023 early
  stopping and threshold selection, and a single frozen 2024 exploratory
  comparison. 2024 coverage informed cohort selection. Record team
  agreement before opening its scores.
- Separate v2 artifacts from the frozen v1 outputs. Fix v2 rule metadata and
  bind prediction inputs to their producing hashes. Keep target eligibility
  fixed for the initial comparison.
- A genuinely unseen evaluation for Pérez at Red Bull needs eligible
  future inputs and a team decision. Historical test reuse is exploratory
  and the locked test still requires explicit human approval.
- The [shared report](https://github.com/lyskawson/f1-pitstop-report) submodule
  is at `ee556297d97b80db27220276171d3eb08082c331`. It covers v1. Reconcile
  teammates' edits before integrating v2 results. Deployment remains
  unverified.

## Next handoff

The next executor brief is
[docs/handoff/prompts/S2-specialist-baseline.md](docs/handoff/prompts/S2-specialist-baseline.md).
Launch it after S1 acceptance. The orchestrator coordinates S2 ownership.

```text
Work in the current f1-pitstop checkout. Read AGENTS.md, PROJECT_STATE.md and
docs/handoff/HANDOFF.md, then execute docs/handoff/prompts/S2-specialist-baseline.md
with the verified data-v1 snapshot at data/raw/v1.
```
