# Project state

Updated on 2026-12-01. Shared entry point for all agents.
Read this on startup, verify live Git/PR state, and update it in each task PR
before returning control or handing work to another agent.

## Human direction

- The team has equal decision authority.
- After supervisor feedback, investigate one driver in one team, selected
  from training-data coverage, with causal context from the full field.
- Retain next-lap tyre-change prediction for the first controlled comparison.
- Report practical event detection, false alarms and timing error alongside
  ranking metrics.

## Verified checkpoint

- Repository: https://github.com/lyskawson/f1-pitstop
- Application checkpoint inspected: f82a10e9eaf9cf7e1b5bf3d215d863b65d862f76
- Later documentation commits publish this shared state and current handoff.
- Last change: T13a dashboard views, PR #25, 2026-11-26.
- CI: https://github.com/lyskawson/f1-pitstop/actions/runs/45836040716
- No open PRs at the 2026-12-01 snapshot.
- Source/reports inspected for handoff. A fresh local test run and full
  targeted quality audit remain part of S1.

## Completed v1

- Raw export/verifier, labels/splits, features/windows, dataset and trainer.
- Six models, validation study and a completed final test.
- Demo pack and all three dashboard views.
- Evidence: reports/validation-v1.md, reports/test-v1.md,
  reports/test-v1-freeze.json and data-v1/runs-v1 GitHub releases.
- Final v1 test was used on 2026-11-26. Preserve its frozen artifacts.

## Active work

- Shared-state setup: PROJECT_STATE.md, AGENTS.md startup/completion rules
  and current orchestrator/executor entry points are delivered together.
- Next task: S1 audit and training-only driver/team cohort.
- Status: S1 brief prepared, implementation not started in this snapshot.
- Owner, branch, PR: to be filled from actual work.
- Driver/team: not selected.
- New features and v2 validation protocol: not yet frozen.

## Important constraints and questions

- Keep all drivers' causal observations when building focal-driver context.
- Establish race-specific driver/team identity from sourced metadata.
- Select the cohort from training coverage and event counts before tuning.
- Define v2 validation before optimisation. Historical test reuse is exploratory.
- Distinguish demonstrated code defects from audit hypotheses.
- Create separate v2 configs/data/run/report paths without replacing v1.

## Current priorities

1. Execute docs/handoff/prompts/S1-audit-driver-and-state.md and publish its
   evidence, state update and next tracked executor prompt.
2. Define a specialist baseline and controlled contextual-feature experiments.
3. Run bounded validation and event/timing analysis.
4. Update the dashboard and readable shared report.

## Report state

- Report repo: https://github.com/lyskawson/f1-pitstop-report
- Application submodule: f1-pitstop-report.
- Prior report covers the six-model v1 study and used test results.
- Integrate teammates' latest edits before updating.
- Append the new study through coherent section updates and current conclusions.

## Next handoff

- Next executor brief: docs/handoff/prompts/S1-audit-driver-and-state.md.
- Next orchestrator entry: docs/handoff/START_ORCHESTRATOR.txt.
- Prompts, task reports, decisions and continuation state belong in this repo.
  Large artifacts have versioned release links and hashes.
- The orchestrator replaces this with the exact next task after acceptance.
- Record commands, artifacts, open decisions and interrupted work when handing
  off. Keep long evidence in tracked reports/ and PRs.
- Record observed source/CI SHAs. Resolve live HEAD from Git on startup.
  Update this file in the task's PR, including pending checks honestly.
