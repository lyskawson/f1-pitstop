Status: DRAFT (issue only after U1 gate a is recorded in PROJECT_STATE.md)

TASK U2 — Freeze the agreed unseen evaluation protocol

Read AGENTS.md, PROJECT_STATE.md, the agreed
[U1 protocol](../../../reports/single-driver-v2/U1-protocol.md) with the
team's recorded amendments, and the S2/S3 model records. Verify live Git
and open PRs. Create the branch `codex/u2-freeze` from updated main.

This task records gate b. It fits, scores and downloads nothing. The test
block is 2025 rounds 13–24 (the v1 test split). It stays locked: read no
test labels, predictions or metrics. The rationale may cite only 2022–2024
and 2025 rounds 1–12 evidence.

## Deliverables

1. Change `Status: PROPOSED` to `Status: AGREED` in the U1 protocol, applying
   only the amendments recorded in PROJECT_STATE.md.
2. `reports/single-driver-v2/U2-freeze.json` with:
   - the SHA-256 of the agreed protocol and the application code SHA;
   - candidate and comparators by name (default: `traffic_logreg`,
     `focal_logreg`, `all_driver_logreg`; constant descriptive only);
   - for each model the exact threshold, config, model file, scaler and
     input-bundle hashes copied from `S3-models.json`, `S3-inputs.json`,
     `S2-models.json` and `S2-inputs.json`;
   - the primary measure, false-alarm limit, comparisons, interval level,
     bootstrap draws and seed, success/tie/failure rules, the fixed test
     race list from `manifests/splits.json` and the no-extension rule,
     exactly as agreed.
3. A script check, run before committing, that recomputes the listed hashes
   from the saved local S2/S3 artifacts and matches the tracked copies.
   Record its output. If the local artifacts are missing, stop and report.
4. Update PROJECT_STATE.md: gate b recorded, freeze file hash, and the next
   brief (U3: the single-run test runner and timely-rate bootstrap, tested
   without test data; scoring needs a separate D4 approval).

## Allowed changes and acceptance

- Allowed: the U1 protocol status and agreed amendments, `U2-freeze.json`,
  PROJECT_STATE.md. No model, config, source, test, contract or decision change.
- Run Ruff lint and format checks, `git diff --check` and the offline test
  suite with `OMP_NUM_THREADS=1`. Open one PR and observe CI. The freeze
  counts only once that PR has merged.
