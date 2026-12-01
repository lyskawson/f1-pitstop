TASK S1 — current-code audit, driver/team cohort and shared state

Work in the actual checkout of https://github.com/lyskawson/f1-pitstop.
Use tracked reports/ for the task summary and reproducible aggregate evidence.
The inspected baseline application main was
f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76 on 2026-12-01. Recheck live main,
open PRs and local work. Preserve teammates' changes.

Outcome: establish the evidence for the single-driver study and update the
shared PROJECT_STATE.md with actual findings. Recommend a driver/team cohort using available
training data. Produce a reproducible coverage audit and a concrete v2 plan.
Keep this first task focused on evidence and shared state.

Read PROJECT_STATE.md, docs/handoff/HANDOFF.md, current source decisions/contracts, the v1
validation/test reports and freeze record, feature/dataset/label/split code,
prediction/training/experiment interfaces, and relevant tests.
The human has approved investigating specialisation to one driver/team with
causal whole-field context. Apply that direction without asking for it again.

Required work:
1. Reconcile what is actually implemented and what remains. Identify stale
   documents and targeted risks affecting this study. Verify the relevant
   tests and demonstrate a suspected defect with a reproducible case before
   calling it a bug. Prioritise causal features, label meaning, cohort
   filtering, train-only scaling, array alignment and evaluation provenance.
2. Verify and inventory the shared raw archive and available metadata.
   Build a versioned per-race driver/team mapping from real sources if it
   can be established. Document source and naming/identity decisions.
   Report a genuine missing input explicitly. Retain full-field context.
3. Implement a small reproducible audit using existing label/exclusion logic.
   Rank training-only driver/team candidates with predeclared tie-breaks.
   Include usable samples, races, positive stops, omissions, seasons and
   missingness after current rules. Recommend the best-supported cohort.
   Check evaluation participation from metadata. Held-out scores and label
   counts must not select the driver.
4. Describe v2 development/validation and the status of the already-used v1
   test. Propose a same-cohort baseline and one specialist model, then a short
   source/availability table for additional features. Explain how the study
   will measure false alarms, detected stops and early/late timing.
5. Update the existing PROJECT_STATE.md with actual evidence, active ownership,
   decisions, remaining issues and the exact next executor prompt path.
   Keep the shared-state workflow in AGENTS.md and handoff entry points
   consistent. All three humans have equal decision authority.
   Shared-state setup is already delivered; proceed with the audit.

Suggested tracked scope:
PROJECT_STATE.md, AGENTS.md (shared-state workflow guidance),
README.md and docs/handoff/ entry points (current-state links),
docs/single-driver-v2.md, reports/single-driver-v2/cohort-audit.md and .json,
a small reproducible audit script under notebooks/, and a sourced metadata
manifest if available. Include focused tests for any new audit logic.
Use existing production APIs. Record production defects for targeted fixes;
complete a small demonstrably necessary fix only with an explicit scope note.
Do not expand this task into a model or pipeline rewrite.

Existing current behaviour is the reference for the coverage audit. Explain
any proposed change in the v2 plan before changing labels, exclusion rules,
schema or evaluation semantics. Preserve v1 frozen configs, models, reports
and release archives. A new experiment must use separate output paths.

Acceptance:
- A command reproduces the candidate table from declared inputs.
- Driver/team identity comes from documented evidence and the recommendation
  follows the stated coverage rule.
- Full-field context is retained and train-only cohort selection is shown.
- PROJECT_STATE.md describes the actual task/branch/decisions, outstanding
  checks, report coverage and one copyable next executor prompt.
- Run existing lint/format and appropriate offline tests; record exact
  results. If a local platform-specific failure occurs, distinguish it from
  a regression with a concrete case and inspect the relevant CI evidence.
- The next model experiment has a clear cohort, validation plan, baseline,
  feature availability inventory and bounded scope.

Use the existing project commands, including:
uv sync --locked --extra train --group app
uv run --offline --no-sync ruff check .
uv run --offline --no-sync ruff format --check .
uv run --offline --no-sync pytest

Dependency installation and downloading existing release assets may need
network access. Tests and processing work offline. Raw data, runs, credentials
and caches stay outside Git. Keep commands and code simple and explainable.

Deliver one branch, suggested codex/single-driver-audit-state, and one PR.
Write the task report in reports/single-driver-v2/S1.md and use it as the
PR body. Store the next executor brief in docs/handoff/prompts/ so the next
human or agent can continue using only the repository.
Push after successful acceptance, create/update the PR and observe CI.
Report exact code/PR/CI references, verified issues versus hypotheses,
recommended cohort, open material decisions and the next step.
The orchestrator will use that result to issue S2.
