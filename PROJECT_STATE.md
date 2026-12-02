# Project state

Updated on 2026-12-02. Read on startup, verify live Git and PRs, and update
this file in each task PR before returning control or handing off work.

## Human direction

- All three human teammates have equal decision authority.
- Investigate one driver in one team from training coverage, with causal context
  from the full field. Keep the next-lap tyre-change target for the first
  controlled comparison.
- Alek selected Max Verstappen at Red Bull on 2026-12-01 to make a later-season
  comparison possible.
- Report detected stops, false alarms and timing error alongside ranking metrics.
- On 2026-12-02 Alek authorized squash merging verified task PRs with green
  CI without separate collaborator approval. [D12](docs/decisions.md#d12--working-with-ai-agents)
- Alek approved the report continuation at this checkpoint, including
  publication after the brief's checks.

## Verified checkpoint

- The application study checkpoint is main `ba12e3224b6594db70d1f78af4bd88f9f5c3cbb0`
  (S3, PR #29). S1–S3 are merged and there were no open PRs at the 2026-12-02
  handoff check. Later documentation can build on this exact evidence revision.
  [Application repository](https://github.com/lyskawson/f1-pitstop) ·
  [Passed checkpoint CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46867836272)
- The initial report handoff merged in PR #30 at `6fd83f61638925e3a25eb77674d6f3b053164608`.
  [PR #30](https://github.com/lyskawson/f1-pitstop/pull/30) ·
  [Handoff CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46897767769)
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
  PR #27 green before the squash merge into main at
  `df49a9e7d4e2833b51231745068d15a1d6c9962d` on 2026-12-02.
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

## S2 specialist comparison

- The local `codex/s2-verstappen` executor completed the comparison from
  S1 head `91f3d6f617979de5a865b25b16f455fe04556332`. S2 code produced the
  inputs at `0059939b3f5340b253e2e5215825ed223706d56a`. Race lists and input
  identities were committed at `4248c09ba93adf5a2dc2ec2131749c6db661c88a`
  before fitting. All six models and their 2024 thresholds were frozen at
  `1aeb39bb3aa99d345622daac0eb92a5290a1e465` before historical scoring.
  [S1 base CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46746583722) ·
  [S2 report](reports/single-driver-v2/S2.md)
- Alek confirmed team agreement on the protocol in the S2 executor chat on
  2026-12-01. The historical comparison used eight eligible races, 482
  rows and 15 labelled changes. The focal MLP led AP at 0.207 and matched
  zero episodes. Each teammate variant detected one timely stop. All
  three paired AP and F1 intervals include zero.
  [Protocol](reports/single-driver-v2/S2-protocol.md) ·
  [Historical evidence](reports/single-driver-v2/S2-historical.json)
- Passed offline lock sync, snapshot verification, all 200 Verstappen
  cutoffs for 17 features, 381 tests with `OMP_NUM_THREADS=1`, Ruff,
  CLI help, frozen hash verification and a cross-check on all saved
  probabilities. No D8 aggregate or subgroup alarm fired. The corrected
  tyre-rule metadata and strict scoring provenance are v2-only.
- On 2026-12-02 the orchestrator reviewed `ccb12169eb83111f3ad9808166f2a8900b482ecb`.
  The four tracked JSON files match the saved artifacts byte-for-byte. Source,
  input, model and prediction hashes passed. The 2024 thresholds and 2025 AP,
  lap F1 and episode counts were reproduced from saved predictions on common
  keys. Ruff lint/format and all 381 tests passed locally.
- S2 was rebased onto the S1 squash merge. The rebased experiment tree
  `00adba8` matches the original S2 tree before this state update. All
  frozen source, input, model and historical prediction hashes passed
  after rebase. All 381 tests, Ruff and CLI checks passed locally. PR #28
  passed Linux CI and was squash merged at `c3d3f9478b709ec19d98d92caa0ad255bdf2f21a`.
  [PR #28](https://github.com/lyskawson/f1-pitstop/pull/28) ·
  [S2 CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46867207510)

## S3 context ablations

- S3 branch `codex/s3-verstappen-context` was rebased onto the S2 squash
  merge. Rebased revision `f447e9e` matches the original experiment files.
  All frozen source, input, fit and 2024 prediction hashes passed after
  rebase. PR #29 passed Linux CI and was squash merged on 2026-12-02.
  [PR #29](https://github.com/lyskawson/f1-pitstop/pull/29) ·
  [S3 PR CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46867637308) ·
  [S3 report](reports/single-driver-v2/S3.md) · [Frozen protocol](reports/single-driver-v2/S3-protocol.md)
- Producer code `ed237f1d`. Inputs, coverage, visit audit and cutoff checks
  frozen at `e837e2eb` before fitting. Four fits and the 2024 comparison
  frozen at `82ca09e0`. These are local pre-rebase SHAs. The S3 input hashes
  cover the S2 code files, both v2 configs, the tracked S2 JSON copies and
  `uv.lock`. If main changes any of them, replay fails and `prepare`/`fit`
  must run again into clean S3 output paths.
- Results on the 2024 development keys: history inputs changed little.
  Traffic inputs raised timely alerts from 3 to 7 for both model families,
  detecting 9 of 28 changes, with 2 and 1 false alarms in 19 races. All
  four paired AP and F1 intervals include zero. No D8 alarm fired.
- Passed offline snapshot verification, S2 provenance checks, 200 seeded
  full-field cutoffs for 21 inputs, a saved-prediction cross-check, Ruff
  lint/format, CLI help, `git diff --check` and 386 tests with
  `OMP_NUM_THREADS=1` on macOS. CPU fits took 13.93 s and 404.0 MiB, so no
  compute handoff is needed.
- The orchestrator reviewed `a4cd01af64a71416a764079b754acee82b91ddd0`.
  All six tracked JSON files match the saved artifacts byte-for-byte. Source,
  input and fit hashes passed. Saved scores reproduce the four model thresholds,
  AP, lap F1 and alert counts on the same 1,046 S2 development keys. Ruff and
  386 tests passed again locally.

## Decisions and open work

- At Alek's request, use larger task cards with grouped, related deliverables.
  [S2](docs/single-driver-v2.md) combines the four baseline configurations and
  two teammate-pit variants. The selected cohort has 52 usable races, 88
  labelled changes and 2,919 usable laps in 2022–2024 and 24 Red Bull grid
  entries in 2025. The initial comparison kept D2 targets and D3 eligibility.
  Its score block was the historical 2025 rounds 1–12, previously used for
  v1 validation.
- Rounds 13–24 of 2025 remain the locked v1 test and require explicit human
  approval for any evaluation. An untouched final estimate requires unseen
  eligible races and a team decision.
- S3 grouped two feature blocks in one task: confirmed tyre-change history
  and position changes/nearby rival pit activity. It compared four new CPU
  fits with frozen S2 predictions on the same 2024 development keys. Before
  any unseen evaluation the team must decide the items listed in the
  [S3 report](reports/single-driver-v2/S3.md#before-a-genuinely-unseen-evaluation).
- At Alek's direction, hand off later runs that exceed local capacity via
  the repository and a short message to a teammate. Record measured needs,
  the exact command and the remaining work before changing machines.
  [Compute handoff](docs/handoff/COMPUTE.md)
- Executors start from this state and their selected task brief. The
  orchestrator uses the role-specific [handoff](docs/handoff/HANDOFF.md).
- The [shared report](https://github.com/lyskawson/f1-pitstop-report) live main
  matched the application submodule pointer `ee556297d97b80db27220276171d3eb08082c331`
  at handoff, with no open report PRs. It covers v1. Recheck the live report
  before integrating v2 results. Deployment remains unverified.

## Next handoff

The receiving teammate takes over ongoing orchestration. Start with
[START_ORCHESTRATOR.txt](docs/handoff/START_ORCHESTRATOR.txt). The first
executor task is to extend the existing LaTeX report with the specialist
study while preserving the original v1 methods and results. Use the tracked
S1–S3 evidence and [the report brief](docs/handoff/prompts/update-report.md).

After the report, verify its published revision and PDF and update this
state. Prepare the next tracked executor brief for unseen evaluation readiness.
Specify the candidate and comparator, primary alert metric, frozen threshold
and eligibility of unseen races from recorded evidence before scoring.
Continue coordinating subsequent tasks until the receiving human hands off.
