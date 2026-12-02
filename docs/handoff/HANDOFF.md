# F1 Pitstop handoff for a single-driver study

Prepared on 2026-12-01 after Alek's consultation with the course supervisor.
This brief supersedes conflicting priorities in the November handoffs.
Use the receiving computer's actual paths and current remote state.

## First response and first task

Act as the orchestrator. Speak Polish with the human and write executor
briefs in English. The human launches executors in separate chats. Read
`PROJECT_STATE.md` at repository root, verify live main and task PR checks,
then give a short status and a copyable launch instruction from the current
Next handoff section. Use high reasoning effort for the specialist study.
All continuation material is tracked in this repository.

[S1's audit report](../../reports/single-driver-v2/S1.md) records the coverage
ranking. The [S2 plan](../single-driver-v2.md) records Alek's selection of
Max Verstappen at Red Bull and the later-season comparison. The remainder
of this handoff includes the original 2026-12-01 study brief.

## Current human direction

The supervisor suggested specialising prediction to one driver in one team
and exploiting positions, other drivers' stops, track conditions and other
information available at prediction time. Alek wants to select a driver with
the largest useful data coverage and try this direction.

This authorizes developing the single-driver study and examining additional
causal features. Alek selected Max Verstappen at Red Bull from the coverage
audit and 2025 roster participation before comparing model scores. Treat
improved performance as a hypothesis to test.

The existing target is a tyre change on lap t+1, predicted at the end of lap t.
Keep that target for the first controlled comparison. Alek also wants a
readable assessment of how many laps early or late an alert is. A direct
time-to-stop target would be a further methodological choice to specify
explicitly. Predicting an optimal strategy would require a separate objective.

All three students have equal authority to propose and agree changes. A/B/C
labels describe work areas. The current human directive takes precedence over
historical workflow instructions. Align repository guidance with the agreed
current process and retain scientific traceability.

## Repository verified for this handoff

Application repository:
https://github.com/lyskawson/f1-pitstop

Verified main on 2026-12-01:
`f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76`
from 2026-11-26, T13a dashboard views, PR #25.
There were no open PRs at the check. Main CI succeeded:
https://github.com/lyskawson/f1-pitstop/actions/runs/45836040716

Source and reports were inspected for this handoff. A full local test run
and independent code audit were left to the first executor task.

Implemented work now includes raw acquisition/export/verification, labels
and splits, causal features and windows, dataset construction, training,
constant/logreg/LightGBM/MLP/GRU/TCN models, validation experiments, one final
test evaluation, the demo pack and three Streamlit views.
Deployment and final reproducibility/documentation still need verification.

Read these current files:

- `docs/contracts.md`, `docs/decisions.md`, `docs/fastf1-findings.md`.
- `reports/validation-v1.md`, `reports/test-v1.md`,
  `reports/test-v1-freeze.json`.
- `src/pitstop/features.py`, `dataset.py`, `splits.py`, `labels.py`,
  `predict.py`, `train.py`, `experiments.py`, `metrics.py`, `evaluate.py`.
- Relevant tests, configs and `app/streamlit_app.py`.
- The [November handoff](https://github.com/lyskawson/f1-pitstop/blob/f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76/docs/handoff/HANDOFF.md)
  for historical evidence, with live Git/PR state determining what remains.

The v1 reports give test AP around 0.105–0.115 for the neural models versus
0.109 for LightGBM, with substantial uncertainty. They describe all eligible
drivers together. Compare a specialist against baselines on the same focal
cohort when assessing v2.

## Existing artifacts

Raw data:
https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1

Archive `v1.tar.gz`, SHA-256:
`f30bff5fdaa6c280203483e878ca1e4c9189761e7471b6e8a83d74d93e09c410`.
The archive covers 92 Race sessions from 2022–2025. Verify the manifest inside
the extracted snapshot with the existing CLI.

Frozen v1 runs:
https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v1

Archive `runs-v1.tar.gz`, SHA-256:
`122b60c80561a9f32d361b2431c44b854ba16691b44d41e2acbb954bc94986f6`.
The runbook describes restoration. Preserve frozen results and assets.

The report repository is https://github.com/lyskawson/f1-pitstop-report.
It is also the application's `f1-pitstop-report` submodule. The inspected
pointer is `ee556297d97b80db27220276171d3eb08082c331`.
Resolve the live report remote before later edits.

## What the initial audit must settle

Start the new study with a targeted correctness and data-quality audit.
Investigate specific behaviours and demonstrate defects with reproducible
cases. Reuse working code as the foundation for the specialist experiment.

Confirmed documentation/state issues:

- README still says the pipeline commands are stubs.
- The historical handoff starts from completed T13a.
- The inspected application checkpoint had no PROJECT_STATE.md. This
  publication adds it at repository root and connects it to agent startup
  and task-completion instructions.
- Raw laps have race/driver numbers but lack explicit canonical driver/team
  identity fields. A race-specific, sourced mapping is needed for this study.

Review risks relevant to v2 include feature availability at cutoff T,
interpretation of gap proxies and lapped cars, tyre-label ambiguity,
`stops_done = Stint - 1` despite penalty/transit Stint increases, train-only
fitting, sample/array alignment and race-level evaluation.
These are audit questions. They have not all been established as bugs.

Current code already supports field-wide feature computation and a set of
retained race/driver pairs. Preserve that separation. Experimental orchestration
contains hard-coded v1 paths and final-config locations. Identify and isolate
the v2 paths before writing new outputs.

## Cohort and information availability

Choose a stable driver identity paired with a team. Resolve identity per race
using sourced metadata, including team changes and naming changes.
Do not treat a car number alone as the full identity or apply today's team
membership retrospectively.

Rank candidates using training data after current quality/exclusion and label
rules. Report usable rows, independent races, positives, omissions, seasons,
missingness and same-team continuity. Use training coverage and event counts
for selection. Predefine tie-breaks and record the selected cohort before
model tuning. Check future evaluation participation using roster metadata
without consulting held-out outcomes.

The target samples can belong to one driver while context includes all
drivers. Compute positions, rivals' stops, gaps and teammate context from
the full time-bounded field, then select focal targets. Fit preprocessing
only on the declared training rows. Retain the current raw data.

Inventory each candidate feature's source, clock, availability, missing-data
rule and intended benefit. Useful candidates include own tyre/stint history,
relative pace, teammate and rival stops, gap/position changes, pit windows,
SC/VSC and race phase, circuit and known special rules. Consider weather and
other streams when their causal observations are actually available.
Internal team plans and future observations remain unavailable.

Weather is absent from the shared v1 raw contract. Identify real metadata or
data gaps before planning new collection. Work with the existing archive
where sufficient and state what any extra acquisition would add.

## Evaluation after seeing v1 test results

The v1 test was evaluated once on 2026-11-26 and its results were shown to
the supervisor. It has influenced the new direction. It cannot provide an
untouched final estimate for a study designed in response to those results.

Preserve the v1 benchmark and define v2's development/evaluation procedure
before tuning. Historical reuse can be described as exploratory. Options for
development include chronological race-blocked validation in the available
training history. Any internal holdout must be excluded from fitting for all
comparators. An existing v1 model trained on those rows is unsuitable as an
independently evaluated comparator for that internal holdout.

A genuinely unseen later period could support a new final evaluation if
available and agreed. Progress on the audit, development and validation can
continue while that final-evaluation choice is being settled.

Measure useful prediction quality with class prevalence, AP, precision,
recall, F1, false alarms per focal driver/race and race-level uncertainty.
For timing, predefine how alert episodes map to stops using a reproducible
causal rule. Report signed/absolute lap errors, misses and false alarms
together. Choosing the closest alert after seeing the true stop would bias
the timing result. Preserve the existing v1 metric definitions as history.

Start with a same-cohort reference, a simple specialist baseline and an MLP.
Then compare additional contextual features in controlled ablations. Expand
model complexity when supported by validation evidence and course needs.
Record a bounded compute/tuning budget before larger runs.

## Shared PROJECT_STATE.md

`PROJECT_STATE.md` is tracked at repository root. AGENTS.md requires startup
reads and completion/interruption updates. S1 starts with the audit and cohort
selection, then updates the existing state with its actual findings.

Every agent must read it on startup, verify live Git and open PRs, and update
it on task completion, interruption or handoff. Include active ownership,
branch/PR, verified code/evidence, decisions, remaining issues, report coverage
and the exact next executor prompt path. Commit the update with the task.

Keep it concise and current. Record pending checks honestly. Resolve current
HEAD from Git at startup. Refer to observed code/CI SHAs instead of inventing
the future hash of a commit that will contain the state file.
Open PR checks and ownership still matter when two students change machines.
Keep executor briefs in docs/handoff/prompts/ and task reports, decisions
and reproducible aggregate evidence in tracked reports/ or docs/ files.
Reference large data/run artifacts through versioned releases and hashes.
A receiving agent can continue from the repository alone. The orchestrator
owns the next-action field.

## Continue and report

After S1, use its evidence to define the v2 protocol and smallest specialist
baseline. Then add contextual features with leakage tests, run bounded
comparisons, and assess event/timing behaviour. Update the existing dashboard
and report with the actual study once results exist.

Use the established orchestrator/executor pattern. Push checked task branches
and open/update PRs through available tooling. Agree merge authorization with
the current human. The November 24 review waiver is historical.
Bring concrete decision changes and material gaps to the human after doing
independent work that is already authorized.

At the end of each work segment, update PROJECT_STATE.md and the shared
report. Preserve the original study and describe the specialist study as
an additional experiment. Use readable Polish and explain results in terms
of detected stops, false alarms and timing. Keep hashes, commands and detailed
implementation inventories in maintenance evidence.

## Compute handoff

Use the local CPU for the bounded specialist comparisons. When a measured
resource limit makes a subsequent run impractical, the current executor
records the observation, completed work and the exact remaining command in
PROJECT_STATE.md and a tracked brief under `docs/handoff/prompts/`.

Record the branch, base and runnable commit, device and dependency versions,
split/config/input hashes, run ID and output locations. Link versioned data
and any required checkpoint archive with SHA-256. Identify the last complete
phase or checkpoint, the supported resume command and how to verify it. If
the runner only supports replaying a phase, state which phase to replay.
Preserve the accepted split and freeze conditions on both machines.

The human sends a short message with the repository, branch and brief path.
The teammate verifies those refs and hashes, launches the agent in the
checkout and returns the completed outputs, actual device, logs and checks
through the same task's handoff or PR. Keep data, caches and credentials out
of Git and keep the task on a single branch.
