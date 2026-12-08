TASK U1 — Propose the protocol for an unseen Verstappen evaluation

Read AGENTS.md, PROJECT_STATE.md, decisions and contracts. Read
`docs/single-driver-v2.md`, the S2 and S3 protocols, reports and tracked
evidence in `reports/single-driver-v2/`, and the experiment 2 chapters of
the shared report. Verify live Git and open PRs before editing. Create the
branch `codex/u1-unseen-protocol` from updated main.

S2 and S3 left every paired AP and F1 comparison unresolved. The traffic
variants lead on timely alerts and precision on 2024, the S2 MLP leads on
AP, and none separates. S3 lists five decisions the team must make before a
genuinely unseen evaluation:
[S3 open decisions](../../reports/single-driver-v2/S3.md#before-a-genuinely-unseen-evaluation).

This task prepares those decisions. It does not make them, does not fit or
score any model and does not download data. All three teammates have equal
authority. The protocol stays PROPOSED until the orchestrator records
their agreement in PROJECT_STATE.md and freezes it in a later task.

## Constraints

- 2025 rounds 13–24 are the locked v1 test. They were scored once on
  2026-11-26 and shaped this study, so they are not unseen for experiment 2.
  2025 rounds 1–12 informed S2. 2024 selected S3 thresholds and epochs.
- The 2026 season is the only clean candidate period. data-v1 ends at 2025.
  Work offline. Do not consult any 2026 lap, pit or result outcome. Do not
  infer 2026 eligibility from memory or the web: the protocol states how a
  human will establish it from sourced roster metadata after acquisition.
- Treat comparability of 2026 as an open question to be checked from
  sourced metadata after acquisition: technical and tyre regulations,
  Red Bull roster continuity for Verstappen, calendar and special rules.
  List what would make the period unsuitable and what then happens.

## Deliverable: `reports/single-driver-v2/U1-protocol.md`

Mark it `Status: PROPOSED` at the top. For each item give the options,
their trade-offs from recorded evidence and one recommendation:

1. **Unseen period and eligibility.** Race list rule, the existing D2/D3
   eligibility filters applied per race, the minimum number of eligible
   races and labelled changes needed to proceed, and the stop rule if it
   is not met. Estimate the expected counts from recorded per-season
   coverage (S1 audit), clearly labelled as an estimate.
2. **Candidate and comparators.** One primary candidate and the reference
   comparators (for example the all-driver logistic and the S2 focal
   logistic). Name the selection evidence used and acknowledge that
   choosing from 2024 makes 2024 selection evidence.
3. **Fit and threshold.** Keep current fits or refit on 2022–2024 with
   frozen epoch counts. State exactly how each threshold is fixed without
   any 2026 data and how the decision is recorded with hashes.
4. **Primary measure and multiplicity.** Propose one primary decision
   measure, for example timely detections under a false-alarm limit per
   race, with AP, lap F1, misses, false alarms per race and signed/absolute
   lap error as secondary. Define the paired race bootstrap, the number of
   comparisons and the correction. Predefine what counts as success,
   tie and failure.
5. **Unresolved continuous-tyre visits.** How they enter labels and history,
   including restarts, consistent with S3.

Then give the ordered gates, each with what is recorded and who signs off:
(a) team agreement on the protocol; (b) freeze of candidate, comparators,
fits, thresholds and code SHA with hashes; (c) human data acquisition;
(d) eligibility from roster metadata only, before outcomes are read;
(e) a single scoring run; (f) reporting. Never score before (b).

## Deliverable: human acquisition plan

A short section, or `docs/handoff/prompts/U-acquire-2026.md`, for the
human downloader: the FastF1 3.9 pin and F1 TV login per D10/D12, the
seasons and session types, a newer versioned F1DB roster source, the
existing `pitstop download`, `download --from-cache --snapshot` and
`verify-data` steps per `docs/runbook.md`, a new versioned
release name with its SHA-256 manifest, and what to check before sharing.
Identify any code change acquisition would need (for example new season
paths or roster handling) as a separate future task.

## Allowed changes and acceptance

- Allowed files: `reports/single-driver-v2/U1-protocol.md`, the optional
  acquisition brief above, the draft brief for the freeze task under
  `docs/handoff/prompts/`, and PROJECT_STATE.md. No source, config, test,
  contract, decisions or report-repository change.
- Every number must come from a tracked file; cite it next to the number.
- Run `uv run ruff check . && uv run ruff format --check .`, `git diff --check`
  and the offline test suite with `OMP_NUM_THREADS=1`; record the results.
- Open one PR, observe CI and update PROJECT_STATE.md with the branch, PR,
  checks and the list of decisions awaiting the three teammates. Return the
  recommendations in a short Polish summary the human can forward to the team.
