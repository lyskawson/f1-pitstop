TASK U3 — Build the single-run test runner for experiment 2 (no test scoring)

Read AGENTS.md, PROJECT_STATE.md, decisions (D2–D4, D8 and the leakage
rules), the AGREED [U1 protocol](../../../reports/single-driver-v2/U1-protocol.md),
[U2-freeze.json](../../../reports/single-driver-v2/U2-freeze.json) and the S2/S3
code (`s2.py`, `s2_data.py`, `s2_metrics.py`, `s3.py`, `s3_data.py`). Verify
live Git and open PRs. Create the branch `codex/u3-test-runner` from main.

Restore the frozen artifacts if they are missing: extract the
`runs-v2-s2s3` release archive at the repository root after checking its
SHA-256 against `U2-freeze.json`.

The test block is 2025 rounds 13–24. **U3 never scores it**: no test
labels, predictions or metrics may be computed, printed or saved. Scoring
is a later task (U4) that needs an explicit human approval under D4.

## Byte-stability constraint

S2/S3 verification hashes `s2.CODE_FILES` and the S3 code files. Do not
edit `s2.py`, `s2_data.py`, `s2_metrics.py`, `s3.py`, `s3_data.py`,
`metrics.py`, `train.py` or the other listed files. Import them, and put
new code in new modules, for example `src/pitstop/u3.py` and
`src/pitstop/u3_metrics.py`, with a config `configs/v2/u3.yaml`.

## Runner

`python -m pitstop.u3 {check,score} --block <name> [--approval <file>]`

1. **Freeze check.** Recompute the U1 protocol SHA-256 and every model,
   threshold, config, scaler and input-bundle hash listed in
   `U2-freeze.json`. Refuse on any mismatch.
2. **Inputs for a block.** Build the Verstappen rows of the named block
   with the frozen S2/S3 feature code from the full race field at cutoff T,
   for the three bundles the frozen models need (`reference15`, `focal15`,
   `traffic17`). Apply the frozen 2022–2023 scalers and never refit. Apply
   D3 and D2 per race. Record the eligible races, scored laps and labelled
   changes before any model is loaded.
3. **Score.** The three frozen models (`traffic_logreg`, `focal_logreg`,
   `all_driver_logreg`) plus the descriptive constant, at the frozen
   thresholds, on identical keys.
4. **Measures** (`u3_metrics.py`): the primary timely rate (offset −1 or 0 in
   the S2 one-to-one episode matching) / labelled changes; false alarms per
   race; a paired race bootstrap of the timely-rate difference with 1,000
   draws, seed 42 and a configurable interval level (97.5% for the two
   protocol comparisons). Omit and count draws with zero labelled changes.
   Compute the secondary measures with the existing S2 code. Apply the D8
   alarm. Classify each comparison as success, tie, failure or halt,
   exactly as in the U1 table. Add the unresolved-visit counts that U1
   section 5 requires.
5. **Single-run lock for the test block.** `--block test` requires
   `--approval` pointing to a tracked approval file containing a non-empty
   human reference, and refuses if the output directory or a lock marker
   already exists. Any other block runs without approval and writes to a
   separate path.

## Verification without test data

- **2024 equivalence:** `score --block selection` (2024) must reproduce the
  frozen 2024 keys, labels, scores, thresholds, AP, F1 and episode counts
  of the three models in `runs/v2/s2/frozen` and `runs/v2/s3/frozen`
  exactly. Do the same for 2025 rounds 1–12 against the S2 historical
  predictions. Record both results.
- Fixture tests: timely-rate matching and bootstrap (including the
  zero-change draw), the outcome rules at their boundaries, the approval
  refusal, the lock refusal, the freeze-mismatch refusal, and that
  `--block test` without approval never loads test rows into a model.
- Repeat the 200 seeded full-field cutoff checks for the inputs the runner
  builds, on non-test blocks.

## Allowed changes and acceptance

- Allowed: new `src/pitstop/u3*.py`, `configs/v2/u3.yaml`, new
  `tests/test_u3*.py`, `reports/single-driver-v2/U3.md` plus its JSON
  evidence for the non-test checks, a draft brief
  `docs/handoff/prompts/U4-score-test.md`, and PROJECT_STATE.md. No change
  to frozen code, configs, contracts or decisions. Never commit runs or data.
- Run Ruff lint and format checks, `git diff --check` and the offline test
  suite with `OMP_NUM_THREADS=1`. Record runtimes. Open one PR, observe CI
  and update PROJECT_STATE.md with real checks and the next step: human
  approval for U4.
