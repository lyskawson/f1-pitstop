# Project state

Updated on 2026-12-10 (T13d circuit outlines, PR #75 merged). Read on startup, verify live Git and PRs, and update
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
- On 2026-12-09 arkregiel directed that experiment 2 be corrected: it froze
  and tested only logistic regressions, which does not fit a neural-network
  project. The main Verstappen models must be the v1 network architectures
  (MLP, GRU, TCN) on the same race-context inputs; logistic regression,
  LightGBM and the constant are baselines only. Experiment 1 stays
  unchanged. [N1 brief](docs/handoff/prompts/N1-verstappen-networks.md)
- On 2026-12-09 arkregiel approved [D13](docs/decisions.md#d13--experiment-2-design-n2):
  experiment 1 is the baseline; experiment 2 seeks the best networks for
  Verstappen in two stages (A: all drivers with race-situation inputs, k = 2
  or 3; B: fine-tuning for Verstappen with leave-one-season-out folds), tested
  once on 2025 rounds 13–24. The 2025 season is the last data block; 2026
  is out of scope. The experiment comes first, then the dashboard (D1),
  and the race replay last.
- On 2026-12-09, after the N2 test, arkregiel approved the optional
  replication of the Sasikumar et al. (2025) protocol on our split
  (train 2022–2024, test 2025 rounds 13–24 after a gate)
  ([R1](docs/handoff/prompts/R1-paper-protocol-replication.md)), and asked
  that the shared report's bibliography cite that paper and drop the links
  to this repository's own files.

## Verified checkpoint

- The application study checkpoint is main `ba12e3224b6594db70d1f78af4bd88f9f5c3cbb0`
  (S3, PR #29). S1–S3 are merged and there were no open PRs at the 2026-12-02
  handoff check. Later documentation can build on this exact evidence revision.
  [Application repository](https://github.com/lyskawson/f1-pitstop) ·
  [Passed checkpoint CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46867836272)
- The initial report handoff merged in PR #30 at `6fd83f61638925e3a25eb77674d6f3b053164608`.
  [PR #30](https://github.com/lyskawson/f1-pitstop/pull/30) ·
  [Handoff CI](https://github.com/lyskawson/f1-pitstop/actions/runs/46897767769)
- Latest merged dashboard change was T13a (PR #25),
  `f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76`. T13b (experiment 2 tab) is
  pending in its PR; see below.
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
- Orchestration was taken over on 2026-12-08 by arkregiel's session from
  application main `eaa4cd867e12ec9fb662b637cbbbd415fb240a13` (main CI
  [46900292378](https://github.com/lyskawson/f1-pitstop/actions/runs/46900292378) passed).

## Shared report with experiment 2

- The report update was pushed directly to report main as
  `3ae6c621441a8168d34c2634f4fef25bbeddfe45` on 2026-12-08, covering
  application `eaa4cd8` (study checkpoint `ba12e32`). The report repository
  has no CI or open PRs. The application submodule pointer now names it.
  [Report commit](https://github.com/lyskawson/f1-pitstop-report/commit/3ae6c621441a8168d34c2634f4fef25bbeddfe45)
- The orchestrator rebuilt the PDF from a clean `git archive` of that commit
  with pdfLaTeX/BibTeX: 18 pages, no errors, LaTeX/BibTeX warnings or
  overfull boxes. This machine's TEXMFHOME holds `xurl` and `abbrvurl.bst`,
  so Overleaf compilation is assumed from standard packages, not tested.
- The PDF and source ZIP are local build outputs (`build/` is ignored) and
  are not hosted in a release. Executor build SHA-256: PDF
  `29c8bb7e3f65157466cd1d0de60b26d08cd2440393ef5ec4ae2ecd9033954d83`,
  ZIP `ab5f0549068791d73ab2247f5fe92ab47b03c5316ad00bf31df97a7c7cefa8b1`.
  A rebuilt PDF differs in hash because pdfLaTeX embeds the build time.
- Review: v1 result numbers are unchanged. The only v1 correction is the
  description of the Qatar 2023 special-rule metadata (a training race, so
  v1 results are unaffected). Every value in the experiment 2 tables, the
  paired-bootstrap table, the abstract and the discussion matches S2.md
  and S3.md.
- Report gaps: no v2 dashboard view, unverified deployment, no T14
  reproduction/Colab work and no unseen evaluation of experiment 2.
- The local `ModuleNotFoundError` for `pitstop` was not a code defect.
  `~/Documents` on this Mac is synced by iCloud Drive, which sets the
  `hidden` flag on dot-paths, and Python skips hidden `.pth` files. On
  2026-12-08 `.venv` was replaced by a symlink to `~/.venvs/f1-pitstop`
  outside iCloud (listed in `.git/info/exclude`). Tests need
  `uv sync --locked --extra train --group app`, as in CI.
- PR #32 CI attempt 1 failed in `test_manifest_archive_roundtrip_and_cache_independence`:
  the subprocess printed a valid result and then aborted at exit
  (`terminate called without an active exception`, return code -6). A
  rerun of the unchanged commit passed. This change touches no code, so
  treat the test as flaky at interpreter shutdown and investigate if it
  recurs. [Run 48125658029](https://github.com/lyskawson/f1-pitstop/actions/runs/48125658029)

## U1 evaluation protocol (AGREED at U2, amended)

- U1 merged in [PR #33](https://github.com/lyskawson/f1-pitstop/pull/33)
  as `9894009`; main CI [48130022108](https://github.com/lyskawson/f1-pitstop/actions/runs/48130022108)
  passed. It fitted, scored and downloaded nothing.
  [Protocol](reports/single-driver-v2/U1-protocol.md) ·
  [Freeze draft](docs/handoff/prompts/U2-freeze-protocol.md)
- **Amendment 2026-12-08 (arkregiel):** experiment 2 is tested on 2025
  rounds 13–24, the existing locked v1 test split. 2026 is out of scope
  (power-unit regulation change; all models are built on 2022–2025). S2/S3
  models were never scored on these rounds. The block is fixed with no
  minimum count or extension; expect about 8–11 eligible Verstappen races.
  The 2026 acquisition draft was withdrawn. Scoring still needs explicit
  D4 approval at gate e. The report must state that the v1 test results
  on these races were seen before the study.
- **Gate a recorded 2026-12-08:** arkregiel accepted the U1
  recommendations without further amendment: (1) primary measure timely rate under at most 0.5 false
  alarms per race, two comparisons at 97.5%; (2) candidate traffic
  logistic vs S2 focal logistic and all-driver logistic; (3) keep the
  frozen fits and 2024 thresholds; (5) keep the D2 omission of unresolved
  continuous-tyre visits and report them.

## U2 blocker (resolved by the U2 reproduction below)

- On 2026-12-08 the U2 executor stopped before any change, as its brief
  requires. `runs/v2/s2/`, `runs/v2/s3/`, `data/processed/v2/s2/` and
  `data/processed/v2/s3/` exist only on the machine that ran S2/S3 (PRs
  #28 and #29, lyskawson). No release holds them; only data-v1 and runs-v1
  exist. The tracked records are mutually consistent: the S2 models and
  inputs hashes recorded in S3 match the tracked files, and the U1
  thresholds and model-file hashes match `S2-models.json` and `S3-models.json`.
- Needed from the S2/S3 machine: publish those four directories as a
  versioned release (proposed tag `runs-v2-s2s3`) with a SHA-256 file,
  after checking them against the tracked records. Fallback if impossible:
  a reproduction task that reruns `pitstop.s2`/`pitstop.s3` prepare/fit into
  clean paths, compares hashes with the tracked records and reports the
  differences, without reading 2025 rounds 13–24.
- **Decision 2026-12-08 (arkregiel):** do not wait for the original
  machine. U2 regenerates the S2/S3 artifacts with the unchanged code
  (code, configs and `uv.lock` are identical to `ba12e32`), compares every
  hash with the tracked records and then freezes. Exact hash matches prove
  reproduction. If only bits differ, the reproduced files may be frozen
  only when thresholds, 2024 metrics and episode counts agree.
- First U2 attempt (2026-12-08, main `323bbf3`, no branch or PR): S2
  `prepare`/`fit`/`historical` reproduced. All 12 input payloads match
  byte for byte. 18 of 31 frozen payloads differ by floating-point noise:
  threshold differences up to 3.0e-4, AP up to 9.8e-5, all counts
  identical and every reported three-decimal value unchanged. S3 refused by
  design because `src/pitstop/s3.py` binds to byte-identical tracked S2
  copies. The orchestrator re-issued U2 with a config-bound S2 record and a
  three-decimal/identical-count acceptance rule. The outputs stay local
  (ignored) for reuse.
- Gate a rests on arkregiel's acceptance; arkregiel chose to proceed. The
  other two teammates can still object on the U2 PR before it merges.

## U2 reproduction and freeze (gate b, merged)

- Branch `codex/u2-freeze` from main `c33000e`,
  [PR #39](https://github.com/lyskawson/f1-pitstop/pull/39). Code commit `1054acb225a0d75880e423dd35ae2357ce4fcdcc`
  binds S3 to an S2 record from its config (`s2_record`, default the
  tracked S2 files) and adds `--config`; two new tests in `tests/test_s3.py`.
  `configs/v2/s3-u2.yaml` points at byte copies of the reproduced S2 records
  in `reports/single-driver-v2/U2/`.
- S2 artifacts reuse the first attempt (producer `323bbf3`). S3
  `prepare`/`smoke`/`fit` ran offline with `OMP_NUM_THREADS=1` on
  `configs/v2/s3-u2.yaml` at `1054acb`: prepare 24.1 s / 290 MiB max RSS,
  smoke 4.5 s / 462 MiB, fit 16.0 s / 464 MiB (macOS arm64). No D8 alarm.
- **Reproduction accepted** ([U2-reproduction.json](reports/single-driver-v2/U2-reproduction.json)):
  S2 inputs 12/12 and S3 inputs 9/9 payloads byte-identical, as are
  `S3-coverage.json` and `S3-visits.json`. Every count, episode count,
  race block and key hash is identical. Refitted payloads differ (S2 frozen
  13/31 match, S2 historical predictions 1/6, S3 frozen 8/21). Thresholds,
  AP and F1 agree at three decimals; largest threshold difference 3.0e-4
  (`teammate_logreg`), largest float difference 1.27e-3 in a bootstrap
  bound. Four descriptive interval bounds differ at the third decimal; none
  appears in S2.md, S3.md or the report sources.
- Gate b: [U1 protocol](reports/single-driver-v2/U1-protocol.md) is AGREED
  (SHA-256 `2857bad6166c8b1b8a8ff3eee14a9b30ab542714c734398ce567c4efd08ce439`).
  [U2-freeze.json](reports/single-driver-v2/U2-freeze.json) freezes
  `traffic_logreg` (0.26827672123908997) against `focal_logreg`
  (0.17744383215904236) and `all_driver_logreg` (0.17519813776016235),
  with config, model, scaler and input-bundle hashes, the measure, limit,
  97.5% Bonferroni intervals, 1,000 draws seed 42, the rules and the 12
  test races. The frozen thresholds are the reproduced values.
- Archive (not published): `runs-v2-s2s3.tar.gz`, SHA-256
  `748321fbe9f036e1c4eb6c8dbde8792becb57c48d6f58c5d9e7ecd703c6b2f79`,
  85 files, kept on arkregiel's machine at `~/f1-pitstop-releases/`.
  Extracted and re-verified against all 79 recorded payload hashes. A
  human publishes it as release `runs-v2-s2s3` with its `.sha256` file.
- Disclosure: S3 `prepare` loads the whole raw `race_control.parquet`,
  which includes messages for 2025 rounds 13–24. It uses only the 2022 and
  2024 visit examples; no test labels, predictions or metrics were read
  or computed. Processed S2/S3 data contain no rounds 13–24 rows.
- Checks passed locally: offline locked sync, 388 tests with
  `OMP_NUM_THREADS=1` (20.7 s), Ruff lint/format, `git diff --check`, CLI
  help. PR CI passed on `b312686` ([run 48137786190](https://github.com/lyskawson/f1-pitstop/actions/runs/48137786190)).
  Pending: CI on this state-only update, team review and merge, and
  publication of the archive.
- After the squash merge the orchestrator records the merge SHA (the
  `application_code_sha` `1054acb` is a branch commit) and checks that
  main's `s3.py`, `configs/v2/s3.yaml`, `configs/v2/s3-u2.yaml` and the
  `U2/` copies still match `source_hashes` in `data/processed/v2/s3/inputs.json`,
  the durable binding. Tag the release on the merge commit.

- Accepted by the orchestrator on 2026-12-08 and squash merged as
  `b0d88b4b` (PR #39). The orchestrator re-checked the four `U2/` copies
  against the local reproduced S2 files (byte-identical), the frozen
  thresholds and file hashes of the three protocol models against
  `U2-freeze.json`, the protocol SHA-256, and the archive SHA-256. On main
  `b0d88b4`, all 22 `source_hashes` in `data/processed/v2/s3/inputs.json`
  match. No run or processed parquet holds a 2025 rounds 13–24 row
  (latest `2025_10_R`). The archive holds only models, configs, metrics
  and derived features, with no local paths or credentials.
- Release `runs-v2-s2s3` was published later; see the U4 section.

## U3 test runner (PR pending merge)

- Branch `codex/u3-test-runner` from main `ff4dc2e`,
  [PR #41](https://github.com/lyskawson/f1-pitstop/pull/41). Code commit
  `1ba393b9b2770abe60859dfc50d497ac36be57fa` adds `src/pitstop/u3.py`,
  `src/pitstop/u3_metrics.py`, `configs/v2/u3.yaml` and 18 fixture tests in
  `tests/test_u3.py`. No frozen S2/S3 code, config, contract or decision
  changed (empty diff against main).
  [Report](reports/single-driver-v2/U3.md)
- **The test block was not scored.** No test labels, predictions or metrics
  were computed. `check --block test` without approval was refused before
  any data was read. No `runs/v2/u3/test*` marker or output exists.
- **Equivalence passed exactly** at `1ba393b`
  ([2024](reports/single-driver-v2/U3-selection.json),
  [2025 rounds 1–12](reports/single-driver-v2/U3-historical.json)).
  Rebuilt keys, labels, flags and scaled inputs equal the frozen bundles.
  All prediction frames equal the frozen ones (2024: 4 models; rounds 1–12:
  the 3 S2 models). Each whole summary record, with thresholds, AP, F1,
  intervals and episode counts, equals the frozen record. Counts: 2024 has
  19 races, 1,046 laps and 28 changes; rounds 1–12 have 8 races, 482 laps
  and 15 changes. The 200-row cutoff audits passed on both blocks, and no
  D8 alarm fired.
- The runner passes C-ordered arrays. Fortran-ordered inputs from pandas
  changed logistic scores by one float32 ulp and flipped one 2024
  `traffic_logreg` alert at its threshold.
- Judgment call: `historical` scores only the S2 models. U1 proposes no new
  scoring of the candidate on seen blocks. The 2024 rule outputs (success
  against focal, tie against all-driver) are a code-path check on the
  selection block, not evidence.
- Local checks passed: offline locked sync, 406 tests with
  `OMP_NUM_THREADS=1` (20.9 s), Ruff lint and format, `git diff --check`,
  CLI help. Score runs (in-process, from the tracked JSON): 2024
  31.75 s / 372.3 MiB; rounds 1–12 25.52 s / 419.8 MiB.
  The approved test path ran end to end once in a scratch directory on
  2024 races with a stubbed approval, and matched the frozen scores. The
  locked race list resolved to the 12 freeze races without reading laps.
  PR CI passed on `86b7a56` ([run 48142422445](https://github.com/lyskawson/f1-pitstop/actions/runs/48142422445)).
  CI on `af23d00` also passed ([run 48142626010](https://github.com/lyskawson/f1-pitstop/actions/runs/48142626010)).
  Pending: CI on the final documentation commit, review and merge.

## U3 test runner (merged) and U4 approval

- U3 merged as `20fae91` (PR #41). The orchestrator confirmed that no
  frozen S2/S3 file changed, that the 18 U3 tests pass locally, and that no
  test output or marker exists. Equivalence: 2024 4/4 and 2025 rounds 1–12
  3/3 prediction frames and summary records equal the frozen ones.
  [U3 report](reports/single-driver-v2/U3.md)
- **D4 approval 2026-12-08:** arkregiel approved a single scoring of the
  frozen models on 2025 rounds 13–24.
  [Approval file](reports/single-driver-v2/U4-approval.json), bound to
  `U2-freeze.json` SHA-256 `814814b3…4dbc`. It names arkregiel alone. The
  other two teammates did not sign it.
- Release `runs-v2-s2s3` was published later; see the U4 section.

## U4 experiment 2 test result (scored once, PR pending merge)

- Branch `codex/u4-score-test` from main `9f1726a`, which holds the D4
  approval. `check` passed. `score --block test` ran **once** on a clean
  tree with `OMP_NUM_THREADS=1`, exited 0 and took 29.9 s with 385.0 MiB
  peak RSS. The marker `runs/v2/u3/test.started.json` stays in place;
  any further test run is refused. [U4 report](reports/single-driver-v2/U4.md) ·
  [Result](reports/single-driver-v2/U4-test.json)
- Eligibility, recorded before scoring: 12 grid entries, 11 eligible races
  (`2025_13_R` wet), 660 scored laps and 16 labelled changes. Qatar 2025 is
  the special-rule race. The 200-row cutoff audit passed. No D8 alarm.
- **Both comparisons are ties** under the U1 rules.
  - traffic minus focal logistic: timely rate 0.188 vs 0.188, Δ 0.000,
    97.5% [−0.290, +0.323].
  - traffic minus all-driver logistic: 0.188 vs 0.063, Δ +0.125,
    [−0.167, +0.400].
  - Candidate false alarms: 0.364 per race (4 in 11), within the 0.5
    limit.
  - All secondary 95% intervals contain zero. Candidate AP is 0.128,
    lowest of the trained models.
- No unresolved continuous-tyre visit occurred in the eligible races.
- Local checks passed: offline locked sync, 406 tests with `OMP_NUM_THREADS=1`
  (19.2 s), Ruff lint and format, `git diff --check`, CLI help. Pending: PR
  CI, team review and
  merge.

- U4 accepted by the orchestrator and squash merged as `118441d` (PR #43).
  `U4-test.json` and `U4-test-started.json` are byte copies of the runner
  outputs. The single-run marker remains in place. The report numbers match
  the result file, and there was no D8 alarm.

- Release [`runs-v2-s2s3`](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v2-s2s3)
  was published by arkregiel on 2026-12-08, targeting `118441d2332115e30babe48d569a14020bf33d56`.
  It holds `runs-v2-s2s3.tar.gz` (SHA-256 `748321fbe9f036e1c4eb6c8dbde8792becb57c48d6f58c5d9e7ecd703c6b2f79`,
  the U2 freeze archive) and `runs-v2-u3.tar.gz` (SHA-256
  `e7c1cf38cfd4ce24a2891d9d66c7b9c378d381bd2c4de61afc33fddee3b826be`,
  the U3 selection/historical outputs, the U4 test run and its marker).
  Both had SHA-256 files. The orchestrator downloaded both and verified
  them against those files.

## Shared report with the experiment 2 test

- The executor pushed report `f14cc8d60473abf6455ceedb517cd427c1fca439`,
  covering application `4b8600c`. The orchestrator then pushed
  `a8d4aa0` to report main. That commit only records the published release
  and the moved submodule pointer in `report-state.json` and
  `evidence-map.md`, with no PDF change. The application's report
  submodule now points at `a8d4aa0`.
- The orchestrator rebuilt `f14cc8d` from a clean `git archive`: 18 pages,
  no LaTeX/BibTeX warnings or overfull boxes. Experiment 1 result values
  are unchanged. The new test section matches `U4-test.json`: 11 races, 660
  laps, 16 changes, timely 3/3/1, both ties with 97.5% intervals, false
  alarms per race 0.36/0.36/0.55, and AP with intervals. The excluded wet race
  `2025_13_R` is the Belgian Grand Prix (from `events.json`).
- Remaining report gaps: unverified deployment, no v2 dashboard view, T14
  reproduction/Colab work, and the single-signer D4 approval.

## T13b experiment 2 dashboard tab (PR pending merge)

- Branch `codex/t13b-dashboard-v2`, [PR #47](https://github.com/lyskawson/f1-pitstop/pull/47). Report: [T13b](reports/T13b.md),
  screenshots in `reports/T13b/` (United States GP, Qatar GP).
- New `src/pitstop/demo_v2.py` exports the committed `demo/v2/` pack (about
  56 KB) from the single U4 test run. It copies values and per-race episodes
  from `U4-test.json` and evaluates nothing. The exporter verified the local
  run against release asset `runs-v2-u3.tar.gz`. Episode totals equal U4
  exactly, and a second export is byte-identical. The export commit is
  `1f0c7d0` (branch).
- The app's fourth tab, "Verstappen (exp. 2)", shows:
  - score per lap with frozen thresholds, real changes, SC/VSC and alert
    classes;
  - a Qatar warning and a per-race table;
  - the summary: timely 3/3/1 of 16, both comparisons **tie** with 97.5%
    intervals, and false alarms per race 0.36/0.36/0.55.

  A missing or inconsistent v2 pack only affects this tab.
- Checks: local `pytest` passed (414 tests, `OMP_NUM_THREADS=1`), Ruff lint
  and format, and `git diff --check`. CI [run 48156393746](https://github.com/lyskawson/f1-pitstop/actions/runs/48156393746)
  passed on `b28d8d1` (414 tests). CI on this state update and team review
  are pending.
- No change to contracts, `docs/contracts.md`, S2/S3/U3 code or the U4
  files. The test block was not rerun.

## Planned finale: race replay (idea from arkregiel, 2026-12-08)

After T13b, arkregiel would like a race replay as the project's finale. It
plays a test race back freely, with adjustable speed. Cars are dots on a
track map, and the pit-stop predictions appear alongside in time. Notes
for the brief:

- data-v1 has lap-level `Time`, `LapTime`, `Position`, pit times,
  compounds and track status for every driver, but no X/Y position
  telemetry. A replay from data-v1 alone can place cars by interpolating
  each driver's progress between lap end times along a track outline.
- A real circuit outline, or true car positions, needs FastF1 position
  data. That means a new human acquisition with an F1 TV account (D10/D12)
  and a versioned release, or a small circuit-outline asset from a
  licensed or permissive source. Decide this before writing the brief.
- The predictions come from the committed `demo/v2/` pack (T13b), so the
  replay stays a dashboard feature that evaluates nothing.
- Decision (arkregiel, 2026-12-08): the fast variant. Dots move on a neutral
  track outline, with positions interpolated from data-v1 lap end times. Speed
  is adjustable, predictions come from `demo/v2/`, and there is no new FastF1
  acquisition. A per-circuit outline is used only if a human adds a
  permissively licensed asset with its license and hash. Brief:
  [T13c race replay](docs/handoff/prompts/T13c-race-replay.md).

- T13b was accepted by the orchestrator and squash merged as `f1ad57f`
  (PR #47). 17 app and exporter tests passed locally. The tab matches U4.
  A small cosmetic issue was found: the experiment 1 selectors sit above
  all tabs. T13c fixes it.

## N1 experiment 2 networks (merged in PR #50)

- Branch `codex/n1-verstappen-networks` from main `70bb9bb`. When work
  started, no PR was open. Commits:
  - `cc5112c`: code (`src/pitstop/n1.py`, `configs/v2/n1.yaml`,
    `tests/test_n1.py`).
  - `c15d8b3`: protocol and 2024 copies.
  - `74c3109`: freeze.
  - `511cf97`: D8 audit (`src/pitstop/n1_audit.py`).

  [N1 report](reports/single-driver-v2/N1.md) ·
  [Protocol](reports/single-driver-v2/N1-protocol.md) ·
  [Freeze](reports/single-driver-v2/N1-freeze.json)
- **Models.** MLP, GRU and TCN (v1 D6 configs, only `input_size` changed;
  seeds 42–44), plus logistic, LightGBM and constant baselines. They were
  fitted on Verstappen's 2022–2023 rows of the frozen S3/U2 `traffic17`
  inputs. GRU and TCN read 15-lap windows with 18 channels built from the
  same rows. Stopping and thresholds were chosen on 2024.
- **Input checks.**
  - The N1 logistic reproduces the frozen `traffic_logreg` exactly, and the
    N1 constant equals the S2 constant.
  - The rebuilt 2025 rounds 1–12 rows equal the S2 `focal15` rows.
  - The window checks and the 200-row cutoff audit passed.
- **2024 (selection).** No D8 alarm. 17 of 18 timely-rate comparisons
  (network seed minus logistic or LightGBM, 97.5%) are ties. The other one,
  `tcn_s44` minus LightGBM, is a success at +0.179 [+0.037, +0.333].
  - The 18 comparisons are not family-wise corrected; the protocol
    records this.
- **Freeze.** [N1-freeze.json](reports/single-driver-v2/N1-freeze.json),
  SHA-256 `bb92daaf1079d0ebfc0a47ff620eae809b190e8f976a1604ff199ea37410cc05`.
  Committed before any 2025 score.
- **2025 rounds 1–12, scored once.** 8 races, 482 laps, 15 changes. A **D8
  alarm** fired: `mlp_s44` has lap F1 0.667 in the special-rule group,
  which is Monaco 2025 alone with 2 changes, and 1 correct alert. So all 18
  recorded outcomes are `halt`.
  - The audit rebuilt all 77 Monaco rows at T(t). Inputs, windows and
    scores were reproduced exactly, and no leakage was found.
  - Every interval contains 0, and no network seed exceeds 0.5 false alarms
    per race.
  - Lifting the halt is a team decision.
  - Every trained model detects at most 3 of 15 changes, with at most 1
    timely detection.
- **Locked test.** 2025 rounds 13–24 were **not read or scored**. `n1.test`
  needs a tracked approval file bound to the freeze, plus a single-use
  marker at `runs/v2/n1/test.started.json`.
- **Dry run of the test path.** It ran in a scratch directory on 2025
  rounds 1–12, with a stubbed approval and the race list redirected. All 12
  score arrays equalled the saved historical scores. No marker or test
  output was created in the repository.
- **Frozen until the N1 test runs.**
  - The freeze's `source_hashes` bind `src/pitstop/n1.py`,
    `configs/v2/n1.yaml`, the six v1 model configs, `configs/v2/u3.yaml`,
    `configs/v2/s3-u2.yaml` and `U2-freeze.json`.
  - They also bind every file in `s3.CODE_FILES`, including `uv.lock`, and
    the protocol and freeze files.
  - A merge that changes any of these files, such as a dependency bump in
    T13c, blocks the N1 test.
  - The commit SHAs above are branch SHAs; the durable binding is
    `source_hashes`. After the merge, rerun `n1.freeze_check` on main.
- **Resources.** CPU, macOS arm64: prepare 23.5 s, smoke 2.6 s / 475 MiB,
  all fits 78.2 s / 503 MiB, 2025 scoring 33.1 s / 395 MiB.
- **Archive (not published).** `~/f1-pitstop-releases/runs-v2-n1.tar.gz`
  on arkregiel's machine, with SHA-256
  `bc7d966295700bc67be5c6502e2871ecc4387a953a035e908fd3444ae8d2fbb7` and 81
  files (`runs/v2/n1/`, `data/processed/v2/n1/`). Publish it with
  `gh release create runs-v2-n1 ~/f1-pitstop-releases/runs-v2-n1.tar.gz ~/f1-pitstop-releases/runs-v2-n1.tar.gz.sha256 --title "N1 runs" --notes "N1 inputs, fits, 2025 rounds 1-12 scores and D8 audit"`.
- **Checks passed locally.**
  - Offline locked sync.
  - 422 tests with `OMP_NUM_THREADS=1` (20.9 s).
  - Ruff lint and format, `git diff --check` and CLI help.
  - `n1.freeze_check` on the final branch.

  PR [#50](https://github.com/lyskawson/f1-pitstop/pull/50): CI
  [run 48269757305](https://github.com/lyskawson/f1-pitstop/actions/runs/48269757305)
  passed on `6609746`. Pending: CI on this state-only update, team review,
  the D8 halt decision, the test-gate decision and merge.
- **Judgment calls.**
  - Tracked byte copies `N1-inputs.json`, `N1-models.json`,
    `N1-selection.json`, `N1-historical.json` and `N1-d8-audit.json`, so
    that report numbers trace to `reports/`.
  - The audit lives in a separate file, because `n1.py` is hashed into the
    freeze.

## N1 test and comparison with experiment 1 (2026-12-09, PR pending)

- PR #50 merged at `38397c5`. N1 runs published as release
  [runs-v2-n1](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v2-n1).
- On branch `orchestrator/n1-test` the N1-versus-v1 comparison was
  specified ([N1-v1-comparison.md](reports/single-driver-v2/N1-v1-comparison.md),
  `src/pitstop/n1_v1.py`, `1afdd1d`) before arkregiel approved one test
  scoring ([N1-approval.json](reports/single-driver-v2/N1-approval.json),
  `8d4e165`). `n1 test` then ran once from that clean commit; the marker
  `runs/v2/n1/test.started.json` exists, so it cannot run again.
- **Result** ([N1.md](reports/single-driver-v2/N1.md#locked-test-2025-rounds-1324)):
  11 races, 660 laps, 16 changes; no D8 alarm. N1 minus the same v1
  network seed on Verstappen's laps: 8 ties and 1 failure (`mlp_s43`, 6
  false alarms in 11 races). Seed-mean timely rate N1 vs v1: MLP 0.104 vs
  0.000, GRU 0.042 vs 0.083, TCN 0.125 vs 0.125. N1 false alarms per race
  0.30–0.39 against 0.91–1.24 for v1 (descriptive).
- The comparison covers the whole approach (Verstappen-only rows,
  2022–2023, 2024 thresholds, race-situation inputs), not the inputs alone.
- Test outputs are packaged as `~/f1-pitstop-releases/runs-v2-n1-test.tar.gz`
  with a `.sha256` file, to be published as release `runs-v2-n1-test`.
- The historical D8 audit was accepted by arkregiel on 2026-12-10.

## Dashboard: experiment 2 networks view (2026-12-09, PR pending)

- Branch `orchestrator/n1-dashboard`. `src/pitstop/demo_n1.py` exports
  `demo/n1/` (about 100 KB) from the N1 test run; the totals, eligibility and
  threshold checks passed. The "Verstappen (exp. 2)" tab now shows the nine
  networks on the 11 test races (race, network and seed pickers; score,
  threshold, real tyre changes, SC/VSC, alarm classes; per-race and overall
  tables). The U4 logistic view moved to a collapsed section. A caption says
  the top selectors apply to the experiment 1 tabs only.
- Checks: full offline suite with `OMP_NUM_THREADS=1`, Ruff and an AppTest
  run on the real packs (no exception; tables equal N1-test.json values).

## N2a experiment 2 Stage A (2026-12-09, PR pending)

- Branch `codex/n2a-all-drivers` from main `aa5564a`; no PR was open when work
  started. Commits (branch SHAs): `8d6545f` code, config and tests
  (`src/pitstop/n2_data.py`, `src/pitstop/n2a.py`, `configs/v2/n2a.yaml`,
  `tests/test_n2a.py`), committed before any input or fit; `aaa4d3d` report and
  byte copies; `52b799c` freeze. [N2a report](reports/experiment2-n2/N2a.md) ·
  [Freeze](reports/experiment2-n2/N2a-freeze.json), SHA-256
  `7b9d3c17b86f8687959e07e13660a7cf1dca156bafbb9c3b33f1267ba7c8129a`.
- **Inputs.** v1 train/val rows and windows unchanged (test rows dropped at load,
  never computed), plus `position_gain` and `nearby_rival_pits_2_k` for every
  driver (S3 definitions, radius k). 200 seeded truncation checks (27 drivers,
  51 races) passed at k = 2 and 3; Verstappen's 2,977 S3 rows reproduced exactly
  at k = 2; every real window step covered; new-input scaling fitted on train.
- **Models.** v1 final configs (`configs/final/*.yaml`; N1 used the D6 starting
  configs), only `input_size` changed; seeds 42–44; 18 fits. Pipeline check:
  v1 MLP s42 refit AP 0.1554 vs saved 0.1549.
- **Selection.** Mean all-driver validation AP over 9 runs: k = 2 0.1442,
  k = 3 0.1456, so **k = 3** is frozen. No D8 alarm.
- **Validation vs v1** (same seed, paired race bootstrap 95%): all drivers, all
  9 AP and lap F1 differences are ties (seed-mean AP MLP 0.151 vs 0.150, GRU
  0.142 vs 0.147, TCN 0.143 vs 0.141). Verstappen (8 races, 15 changes, same
  thresholds): seed-mean AP MLP 0.218 vs 0.195, GRU 0.187 vs 0.199, TCN 0.220
  vs 0.177; every interval contains 0.
- **Frozen for N2b.** The freeze binds `n2_data.py`, `n2a.py`, `s3_data.py`,
  train/predict/metrics/evaluate, the three model files, final configs,
  `uv.lock`, splits, roster, the raw manifest and v1 `preprocess.json`.
  Changing any of them blocks `n2a freeze-check`. Stopping epochs (for N2b
  folds) are in each run's `history.json`, hashed in the freeze.
- **Resources.** CPU macOS arm64, `OMP_NUM_THREADS=1`: prepare 30.1 s / 571 MiB,
  18 fits 3,328.4 s in total / 1,109 MiB peak (TCN 399–643 s each), evaluation 222.6 s.
- **Archive (not published).** `~/f1-pitstop-releases/runs-v2-n2a.tar.gz` on
  arkregiel's machine, SHA-256
  `34e9a1defdb5354a8dc5879f47697b33310662e6eddaab9a6844b26c3e4b2995`, 119 files
  (`runs/v2/n2/`, `data/processed/v2/n2/`). Publish it with
  `gh release create runs-v2-n2a ~/f1-pitstop-releases/runs-v2-n2a.tar.gz ~/f1-pitstop-releases/runs-v2-n2a.tar.gz.sha256 --title "N2a runs" --notes "N2a Stage A inputs, 18 fits and validation results (test not read)"`.
- **Checks passed locally.** Offline locked sync; 441 tests with
  `OMP_NUM_THREADS=1` (22.2 s); Ruff lint and format; CLI help;
  `git diff --check`; `n2a freeze-check`. PR
  [#54](https://github.com/lyskawson/f1-pitstop/pull/54): CI
  [run 48322652146](https://github.com/lyskawson/f1-pitstop/actions/runs/48322652146)
  passed on `4d35d95`. Pending: CI on this state-only update, team review,
  merge, and publishing the archive. After the squash merge rerun
  `uv run python -m pitstop.n2a freeze-check` on main.
- **Judgment calls.** Final rather than starting configs (above); the paired
  same-seed comparison with v1 was added to the side-by-side tables; the
  table renderer was a scratch script, so every table value is read from
  `N2a-validation.json`.

## N2b experiment 2 Stage B (2026-12-09, PR pending; test scored once)

- Branch `codex/n2b-fine-tuning` from main `24b10dc`; N2a merged (`e3e137e`),
  no open PR at start, `n2a freeze-check` passed before work. Commits (branch
  SHAs): `c9331a9` code, config and tests (`src/pitstop/n2b.py`,
  `configs/v2/n2b.yaml`, `tests/test_n2b.py`) before any run; `04037ff` report,
  copies and [test protocol](reports/experiment2-n2/N2-test-protocol.md);
  `c703386` [freeze](reports/experiment2-n2/N2b-freeze.json), SHA-256
  `bbc23d722b4ca2c2627e5fdccb9c235c21273918d351f1db29a1d5d60d3a9637`.
  [N2b report](reports/experiment2-n2/N2b.md).
- **Method.** Stage A k = 3 networks fine-tuned on Verstappen's 3,401 v1 rows
  (60 races, 103 changes) at lr/10, no early stopping; four
  leave-one-season-out folds (folds 1–3 pretrain new all-driver networks for
  the Stage A stopping epoch with fold-fitted scaling; fold 4 starts from Stage
  A). E = best pooled out-of-fold AP over epochs 0–30 (ties smaller), threshold
  = best pooled lap F1 at E (ties larger). Fixed-epoch loop reproduces Stage A
  weights exactly (MLP/GRU/TCN s42).
- **Chosen.** E: MLP 0/4/5, GRU 10/0/2, TCN 0/0/0 (seeds 42/43/44): five of nine
  runs gain nothing from fine-tuning; largest pooled AP gain +0.009 (GRU s42).
  Thresholds MLP 0.1165/0.1023/0.1547, GRU 0.1736/0.1749/0.1124, TCN
  0.0906/0.1274/0.1412. Pooled U1 false alarms 0.38–0.95 per race (only MLP
  s44 ≤ 0.5). No D8 alarm. Fold 4 seed-mean AP v1 / Stage A / Stage B: MLP
  0.195/0.218/0.223, GRU 0.199/0.187/0.199, TCN 0.177/0.220/0.220.
- **Test gate (state before approval).** 2025 rounds 13–24 were not read until
  the approval below. The protocol and both freezes
  are committed; `n2b dry-run` ran the scoring path on 2025 rounds 1–12 in a
  temporary folder (36 comparisons, no marker, no v1 test file); its Stage A and
  v1 values equal N2a-validation.json exactly (`N2b-dry-run-check.json`).
  **Blocks the test:** any merge that changes a file bound by the N2b freeze
  (`n2b.py`, `n1_v1.py`, `u3_metrics.py`, `s2_metrics.py`, `dataset.py`,
  configs, freezes, and everything N2a binds, including `uv.lock`), e.g. in D1. Next step
  needs explicit human approval: commit `reports/experiment2-n2/N2-approval.json`
  (`block: test`, human `reference`, `n2a_freeze_sha256`, `n2b_freeze_sha256`),
  then `uv run python -m pitstop.n2b test --approval reports/experiment2-n2/N2-approval.json`,
  then write `N2.md`.
- **Resources.** CPU macOS arm64, `OMP_NUM_THREADS=1`: 36 fold fits 2,762 s
  (TCN 2,584 s), peak 670 MiB; selection 146 s; dry run 178 s / 1,160 MiB.
- **Archive (not published).** `~/f1-pitstop-releases/runs-v2-n2b.tar.gz`,
  SHA-256 `387b8632d9eab60172679eb18fe609984e07a91226bfbf0ee6c20887443b530a`,
  140 files (`runs/v2/n2/n2b/`, `data/processed/v2/n2/n2b/`). Publish with
  `gh release create runs-v2-n2b ~/f1-pitstop-releases/runs-v2-n2b.tar.gz ~/f1-pitstop-releases/runs-v2-n2b.tar.gz.sha256 --title "N2b runs" --notes "N2b fold fits, selection and final Stage B models (test not read)"`.
- **Checks passed locally.** Offline locked sync; 451 tests with
  `OMP_NUM_THREADS=1` (22.4 s); Ruff lint and format; CLI help;
  `git diff --check`; `n2a freeze-check` and `n2b freeze-check`. PR
  [#56](https://github.com/lyskawson/f1-pitstop/pull/56): CI
  [run 48337139987](https://github.com/lyskawson/f1-pitstop/actions/runs/48337139987)
  passed on `c3be0e3`. Pending: CI on this state-only update, team review,
  merge, the test approval.
- **Judgment calls.** Fold 1–3 scaling refits all 11 standardized inputs (not
  only the two new ones); v1 appears only next to fold 4 (v1 trained on
  2022–2024); the protocol keeps the all-driver Stage A thresholds on
  Verstappen's keys. A protocol draft compared lap-event false alarms with the
  U1 limit; it was corrected to U1 episode false alarms before the freeze.

## N2 test (2026-12-09, scored once, same PR #56)

- arkregiel approved one scoring in the executor chat ("Zgadzam się na
  jednorazowy test N2 na 2025 rundy 13–24"), recorded in
  [N2-approval.json](reports/experiment2-n2/N2-approval.json) (`f8a4e63`), bound
  to both freeze hashes. `n2b test` ran once from that clean commit; the
  marker `runs/v2/n2/test.started.json` exists, so it cannot run again.
  [N2 report](reports/experiment2-n2/N2.md) ·
  [N2-test.json](reports/experiment2-n2/N2-test.json).
- 11 races (rounds 14–24), 12,354 laps / 301 changes all drivers; Verstappen 660
  laps / 16 changes. No D8 alarm.
- **Verstappen, U1:** 27 of 27 comparisons (Stage B − v1, Stage A − v1, Stage B
  − Stage A per seed) are failures: every candidate exceeds 0.5 false alarms
  per race (Stage B 0.91–2.09, Stage A 1.00–1.82; v1 0.82–1.55); no interval
  has a lower bound above 0. Seed-mean timely rate v1 / A / B: MLP
  0.000/0.083/0.125, GRU 0.083/0.062/0.125, TCN 0.125/0.146/0.062.
- **All drivers, Stage A − v1 AP (95%):** 7 ties, TCN s42 higher (+0.015), TCN
  s44 lower (−0.008).
- **Archive (not published).** `~/f1-pitstop-releases/runs-v2-n2-test.tar.gz`,
  SHA-256 `33602626cd25727ae63ff4b9ee12d6130b9f4031f26c35365cdb3e19e4d92774`,
  48 files (`runs/v2/n2/test/`, marker). Publish with
  `gh release create runs-v2-n2-test ~/f1-pitstop-releases/runs-v2-n2-test.tar.gz ~/f1-pitstop-releases/runs-v2-n2-test.tar.gz.sha256 --title "N2 test" --notes "One N2 scoring of Stage A and Stage B on 2025 rounds 13-24"`.

## Plan after N1 (2026-12-09)

Tasks run one at a time, in this order:

1. [N2a](docs/handoff/prompts/N2a-all-drivers-context.md): Stage A, the v1
   networks on all drivers with the two race-situation inputs at k = 2 and
   k = 3; k chosen on validation; frozen. No test read.
2. [N2b](docs/handoff/prompts/N2b-verstappen-fine-tuning.md): Stage B
   fine-tuning with four leave-one-season-out folds; test protocol; stop
   for approval; then one test of Stage A and Stage B against experiment 1.
   If the results disappoint, a later variant may use forward-in-time folds,
   compared with this one on validation only (arkregiel, 2026-12-09).
3. [D1](docs/handoff/prompts/D1-dashboard-rebuild.md): dashboard in Polish
   with three tabs (Start, Eksperyment 1, Eksperyment 2), per-tab controls,
   seed control, tyre-degradation panel, all 11 test races.
4. [R1](docs/handoff/prompts/R1-paper-protocol-replication.md): the paper's
   protocol replicated step by step on our split, tested once on 2025
   rounds 13–24 after approval.
5. Shared report update: experiment 2 story (U4, N1, N2), D13 reasons
   including why cross-validation is used in experiment 2 and not in
   experiment 1, the fold design and its limits, the test-reuse caveat, and
   the comparison with Sasikumar et al. (2025) using R1. Bibliography: cite
   the paper (doi:10.3389/frai.2025.1673148), FastF1 and F1DB (CC BY 4.0
   attribution); remove the entries that link to this repository's own
   files and releases (`project`, `findings`, `datav1`, `validation`,
   `test`, `s1`–`u4`) and the citations to them.
6. Race replay ([T13c](docs/handoff/prompts/T13c-race-replay.md)), revised
   for experiment 2.

## D1 dashboard (2026-12-09, PR #60)

- Branch `codex/d1-dashboard` from main `0ff3972`. The app has three Polish
  tabs (Start, Eksperyment 1 — cała stawka (baseline), Eksperyment 2 —
  Verstappen) with per-tab controls including seed (default 42), a two-panel
  chart (score, threshold, changes, SC/VSC, alarm classes; unscaled tyre age
  and `stint_deg`), the field heatmap and copied tables. The U4 and N1 views
  are removed. [Runbook](docs/runbook.md#d1-dashboard) ·
  screenshots in `app/screenshots/`.
- New exporter `src/pitstop/dashboard_packs.py` wrote `demo/exp1/`
  (1,102,185 bytes) and `demo/exp2/` (158,557 bytes) from export commit
  `0cecfbf`; a second export was byte-identical. Episode totals equal
  `N2-test.json` exactly for the nine v1 networks and the 18 N2 networks; the
  v1 baselines have no reported episode totals (their lap alarms are checked
  through precision and recall). Nothing was trained, scored or evaluated.
- Old packs `demo/*.parquet|json`, `demo/v2/`, `demo/n1/` deleted (the reports
  and old exporters keep them reproducible). Outside the allowed list:
  `tests/test_demo.py` lost its one test that ran the app on the old T12b pack.
- Checks: offline pytest (457 passed), Ruff lint/format and `git diff --check`
  passed locally. [PR #60](https://github.com/lyskawson/f1-pitstop/pull/60):
  the first CI run failed because a test fix was left uncommitted; CI passed on
  `f00a5a1` ([run](https://github.com/lyskawson/f1-pitstop/actions/runs/48348807051)).
  Pending: CI on this state update, team review and merge.

## R1 paper protocol (2026-12-09, PR #61 pending; test scored once)

- Branch `codex/r1-paper-protocol` from main `e2fe299`. Brief:
  [R1](docs/handoff/prompts/R1-paper-protocol-replication.md). Code `src/pitstop/r1.py`,
  config `configs/v2/r1.yaml` (moved from the brief's `configs/r1.yaml` because the contract
  test `test_all_configs_load` allows only the v1 configs at the top level), tests
  `tests/test_r1.py`, report [R1.md](reports/paper-replication/R1.md).
- Amendment approved by arkregiel on 2026-12-09, before any test read: arms R1L and R3L
  (R1 and R3 plus the raw FastF1 lap time of lap t and its change from lap t-1, missing
  values filled with the training median, scaling on training rows), and R4 built on R3L.
  Reason: v1 `lap_time_rel` masks in-laps, so the paper's suspected main signal was untested.
- Fitted R1, R1L, R2, R3, R3L × seeds 42-44 (15 fits, 0.5-21 min each, one CPU thread) on
  2022-2024 with validation on 2025 rounds 1-12 (R1, R1L) or random 2022-2024 windows
  (R2, R3, R3L). Validation seed-mean F1: R1 0.708, R1L 0.950, R2 0.558, R3 0.595, R3L 0.892
  ([R1-validation.json](reports/paper-replication/R1-validation.json)). Above 0.6 is
  expected here and is not a D8 stop for this task.
- Frozen: [R1-freeze.json](reports/paper-replication/R1-freeze.json), SHA-256
  `90d2cdac5177abdb27a43ad86af60b217c8aa64d117d892a8e2e99b36e949ad3`, code commit
  `6aebaa4` (pre-gate fits from `cdbd2a8` for R1-R3 and `46f6642` for R1L/R3L; the freeze
  checks every fit config against the current config). A first freeze bound the old config
  path and was dropped before any test read. `r1 freeze-check`, `n2a freeze-check` and
  `n2b freeze-check` pass. Dry run on 2025 rounds 1-12 passed
  ([R1-dry-run.json](reports/paper-replication/R1-dry-run.json)); no marker
  `runs/r1/test.started.json` and no `runs/r1/test/` exist.
- Checks: offline pytest 475 passed (`OMP_NUM_THREADS=1`), Ruff lint and format, `git diff
  --check` passed locally; a full-result write of the scoring code on 2025 rounds 1-12 passed
  (scratch, not tracked). [PR #61](https://github.com/lyskawson/f1-pitstop/pull/61) (draft):
  CI passed on `9cfcf46` ([run](https://github.com/lyskawson/f1-pitstop/actions/runs/48360491019)).
- Local archive of the frozen fits (not yet a release): `~/f1-pitstop-releases/runs-r1-pregate.tar.gz`,
  SHA-256 `608a853dcc44dbf86202607e189ec747b35e74bd03d9556e4ee9ae19f8d74712` (on the
  executor's machine; the final `runs-r1` release follows the test).
- Approval: arkregiel in the R1 executor chat on 2026-12-09 ("Zgadzam się na jednorazowy test
  R1 na 2025 rundy 13–24 …"), recorded in
  [R1-approval.json](reports/paper-replication/R1-approval.json) bound to the freeze. R4
  (on R3L) fitted after it for seeds 42-44 (11-17 min each); one scoring of R0-R4 on
  2025 rounds 13-24; marker `runs/r1/test.started.json` claimed (a second run is refused,
  checked). R0 reproduced `test-v1` (AP 0.113, F1 0.189).
- Test seed-mean F1 / AUC-PR ([R1-test.json](reports/paper-replication/R1-test.json)):
  R0 0.189/0.112, R1 0.656/0.704, R1L 0.902/0.948, R2 0.529/0.548, R3 0.527/0.609,
  R3L 0.901/0.932, R4 0.912/0.947 (R4: random 20% of 2022-2025 windows, row bootstrap).
  Main reading: the paper's target (in-lap t) with inputs of lap t explains most of the gap;
  the raw lap time adds about +0.25-0.37 F1; SMOTE/1:3/random validation lowered F1; the
  random test (R4) added only 0.011 F1. Plain words in
  [R1.md](reports/paper-replication/R1.md).
- At arkregiel's request, a validation-only check of the R1 inputs
  (`src/pitstop/r1_inputs.py`, [R1-input-signal.json](reports/paper-replication/R1-input-signal.json)):
  on the in-lap the driver loses 1.4 places and 2.3 s to the car ahead; shuffling lap t's
  `position` drops R1 validation AP by 0.69.
- Release [runs-r1](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-r1):
  `runs-r1.tar.gz` (all of `runs/r1`), SHA-256
  `6dc96848a989307826562d44645942cde60a02456d851c3624473e0de5a4180e` (download checked).
- Pending: CI on the final PR state, team review and merge. Experiments 1 and 2 unchanged.

## Shared report with N2 and R1 (2026-12-09, PR pending)

- The executor of [update-report-n2](docs/handoff/prompts/update-report-n2.md)
  pushed report main
  [`ee218e66cebf3e23ca2071bbeb95406f7b633fd7`](https://github.com/lyskawson/f1-pitstop-report/commit/ee218e66cebf3e23ca2071bbeb95406f7b633fd7)
  (previous `a8d4aa0`), covering application `f754995` (CI run
  [48377649312](https://github.com/lyskawson/f1-pitstop/actions/runs/48377649312),
  476 tests). Nothing was trained or evaluated; every number comes from
  `reports/` (N1, N2a, N2b, N2, R1) or the paper PDF (Bi-LSTM F1 0.81 in its
  Table 2, AUC-PR 0.879 in its Figure 9).
- Content: introduction starts from the paper; experiment 2 methods describe
  Stage A/B, why CV is used only there and its limits, with S2/S3/U4/N1 as a
  short history (their result sections and tables removed); new results
  4.4-4.6 and section 4.7 "Porównanie z protokołem artykułu"; D1 dashboard
  description with Figure 3.2 (crop of `app/screenshots/experiment2.png`,
  box and hashes in `evidence/provenance.json`); new conclusions, limitations
  and future work; bibliography cites only the paper, FastF1 and F1DB.
  Experiment 1 text and numbers unchanged.
- Checks: pdfLaTeX + BibTeX build with no warnings, undefined references or
  overfull boxes; 20 pages rendered and inspected; the source ZIP
  (`git archive` of `ee218e6`) builds the same 20 pages from a clean extraction.
- This PR changes only PROJECT_STATE.md. The application's report submodule
  pointer still names `a8d4aa0`; moving it to `ee218e6` is left to the
  orchestrator.
- Remaining report gaps: unverified deployment, T13c race replay, T14
  README/Colab, and single-signer approvals (D4, N2, R1).

## D2 dashboard tab for the paper comparison (2026-12-09, PR pending)

- Branch `codex/d2-paper-tab` from main `1827218`
  ([brief](docs/handoff/prompts/D2-dashboard-paper-tab.md)). New fourth tab
  **Porównanie z artykułem**; the three D1 tabs are unchanged (two app tests
  that listed exactly three tabs now list four). [Runbook](docs/runbook.md#d1-dashboard) ·
  screenshot `app/screenshots/paper.png` (Dutch Grand Prix, driver 1, R1, seed 42).
- New exporter `src/pitstop/dashboard_r1.py` wrote `demo/r1/` (1,294,855
  bytes) from export commit `c0e3958`; a second export was byte-identical.
  Nothing was trained, scored or evaluated: scores are the saved
  `runs/r1/test` predictions, thresholds the frozen ones. Checks in the
  exporter: result equals `R1-test.json`; thresholds equal the R1 and v1
  freezes; rows, positives, races, precision and recall per arm and seed
  equal `R1-test.json`; tables equal R1.md lines.
- The local report-submodule pointer change (to `ee218e6`) was left untouched
  and is not in this PR; the export ran with a one-off git setting that makes
  the clean-tree check ignore that submodule (runbook).
- Checks: offline pytest 486 passed (`OMP_NUM_THREADS=1`), Ruff lint and
  format, `git diff --check`; `n2a`, `n2b` and `r1` freeze-checks pass.
  [PR #65](https://github.com/lyskawson/f1-pitstop/pull/65): CI passed on
  `f71f3cc` ([run](https://github.com/lyskawson/f1-pitstop/actions/runs/48387547068)).
  Pending: CI on this state update, team review and merge.

## T13c race replay (2026-12-10, PR pending)

- Branch `codex/t13c-race-replay` from main `d005bf5`
  ([brief](docs/handoff/prompts/T13c-race-replay.md)). New fifth tab
  **Odtworzenie wyścigu**; the four existing tabs are unchanged (two app
  tests that listed four tabs now list five, as in D2).
  [Runbook](docs/runbook.md#d1-dashboard) · screenshots
  `app/screenshots/replay-start.png`, `replay-stop.png`, `replay-late.png`
  and `replay-stop.gif` (Azerbaijan Grand Prix, Stage A, MLP, seed 42:
  Verstappen's only change on lap 40 and its timely alarm).
- New exporter `src/pitstop/dashboard_replay.py` wrote `demo/replay/`
  (`laps.parquet` 255,105 bytes, `metadata.json` 10,518 bytes) from export
  commit `b3b4f42`; a second export was byte-identical. Source checks:
  `laps.parquet` equals the data-v1 manifest hash; only the 11 races of
  `demo/exp2/metadata.json`. 60 missing lap times filled from the previous
  lap end, 9 FastF1-generated laps dropped, no label clash (all listed in
  `metadata.json`). Nothing was trained, scored or evaluated; the tab uses
  only `demo/exp2/` scores, frozen thresholds and episodes.
- Player: `st.iframe` with `app/replay_player.html` (plain JavaScript on
  SVG, data embedded as JSON, no network request). The brief named
  `streamlit.components.v1.html`; Streamlit 1.67 marks it deprecated and
  points to `st.iframe`, which renders the same iframe. Interpolation of
  positions happens in the browser only; the exporter computes the lap
  starts and pit-lane stays it uses, and its tests cover them. `TrackStatus`
  SC/VSC (4; 6/7) equals the `sc`/`vsc` columns of `demo/exp2/` on all 660
  Verstappen test laps.
- Checks: offline pytest 500 passed (`OMP_NUM_THREADS=1`), Ruff lint and
  format, `git diff --check`; `n2a`, `n2b` and `r1` freeze-checks pass.
  Playback, speed and scrubber checked in headless Chromium against the
  real packs (no page errors). [PR #68](https://github.com/lyskawson/f1-pitstop/pull/68):
  CI passed on `f177420` ([run](https://github.com/lyskawson/f1-pitstop/actions/runs/48530413140)).
- Fix after review: the order list marked lapped finishers as DNF; a car now
  counts as retired only if its last lap ends before the winner's finish
  (one AppTest covers a lapped finisher). Pending: CI on this fix, team
  review and merge.

## T14 README (2026-12-10, PR pending)

- Branch `codex/t14-readme` from main `a71d384`
  ([brief](docs/handoff/prompts/T14-readme.md)). Only `README.md` and this
  file change. The README covers the prediction task, results in brief
  (experiment 1, experiment 2 and R1), the dashboard (two screenshots, five
  tabs, run command), reproduction, a repository map with the report build,
  the team and course, and links for working on the project at the end.
- Every number in the README was found in `reports/test-v1.md`,
  `reports/experiment2-n2/N2.md`, `reports/paper-replication/R1.md` or D3
  (script check). The relative links resolve, and the four external links
  returned HTTP 200.
- Commands were copied from the runbook (T2, T4, T5, T8, D1) or, for the
  data-v1 download, from the runbook's runs-v1 pattern with the release
  asset names. Checked offline: `--help` of `verify-data`, `build-dataset`,
  `train` and `evaluate`; `verify-data` on the local snapshot (exit 0); the
  dashboard command starts with five tabs and no error. The data download,
  training, evaluation and LaTeX build were not run (no training, no
  evaluation, submodule untouched).
- Checks: pytest, Ruff and `git diff --check` pass locally. Pending: CI,
  team review and merge.

## T13d circuit outlines (2026-12-10, PR #75)

- Branch `codex/t13d-circuit-outlines` from main `b629ca3`
  ([brief](docs/handoff/prompts/T13d-circuit-outlines.md)). The replay tab
  draws each test race on its real outline (bacinger/f1-circuits `fda4a2f`,
  MIT); controls, predictions and the causal display are unchanged; the
  other four tabs do not change. [Runbook](docs/runbook.md#replay-pack-t13c).
- New tracked `assets/circuits/start_finish.json`: start/finish point index
  0 on all 11 outlines; direction as listed except Singapore (reversed: the
  points run clockwise, Marina Bay anticlockwise). Placed offline from the
  known layout of each circuit (main straight into turn 1, the direction of
  turn 1, clockwise or anticlockwise; the orientation of the points matched
  the known direction on the other 10). **No map was consulted**:
  `confirmed_against` is null and a human must confirm the 11 images in
  `app/screenshots/circuits/` before merging. Least certain: the position
  of the line along Mexico City's long main straight.
- The exporter checks every GeoJSON hash against `assets/circuits/manifest.json`
  and writes `demo/replay/circuits.json` (203,869 bytes) beside the
  unchanged `laps.parquet`; export commit `022504b`, a second export was
  byte-identical. GeoJSON files and the licence are unchanged.
- Replay screenshots (`app/screenshots/replay-{start,stop,late}.png` and
  `replay-stop.gif`) were retaken on the outline (Azerbaijan GP, Stage A,
  MLP, seed 42).
- Checks: offline pytest 508 passed (`OMP_NUM_THREADS=1`), Ruff lint and
  format, `git diff --check`; `n2a`, `n2b` and `r1` freeze-checks pass.
  Playback checked in headless Chromium (no page errors). Pending: human
  confirmation of the start/finish images, CI, team review and merge.

## Next handoff

N2, D1, R1, D2, T13c and T14 are merged (T14, the final English README, as
PR #72). The team accepted the shared report on 2026-12-10 (arkregiel); the
submodule points to report `09f4bf1` (five dashboard tabs, README done, Colab
dropped per D10). The N1 historical D8 audit was accepted by arkregiel on
2026-12-10. The dashboard is not deployed: arkregiel decided on 2026-12-10
not to publish it. Circuit outlines for the 11 test races are in
`assets/circuits/` (bacinger/f1-circuits `fda4a2f`, MIT). T13d is merged as PR #75; arkregiel confirmed the start/finish points and directions visually on 2026-12-10. No next executor brief is tracked; all planned work is done.
