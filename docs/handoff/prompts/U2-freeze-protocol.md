TASK U2 — Reproduce the S2/S3 artifacts and freeze the agreed protocol

Read AGENTS.md, PROJECT_STATE.md, the amended
[U1 protocol](../../../reports/single-driver-v2/U1-protocol.md), and the S2/S3
reports and tracked JSON in `reports/single-driver-v2/`. Verify live Git and
open PRs. Create the branch `codex/u2-freeze` from updated main.

The original S2/S3 runs were never shared; only their hashes are tracked.
arkregiel decided on 2026-12-08 to regenerate them here. The test block,
2025 rounds 13–24, stays locked: read no test labels, predictions or
metrics. S2 `historical` scores only 2025 rounds 1–12, already seen.
Make no new modelling choices.

## State at issue (orchestrator check, 2026-12-08)

A first attempt on this machine already completed S2 `prepare`, `fit` and
`historical` from main `323bbf3`. The outputs in `data/processed/v2/s2/` and
`runs/v2/s2/` are ignored by Git; keep them, since the runner refuses to
overwrite a completed phase.

- All 12 S2 input payloads match `S2-inputs.json` byte for byte. Only
  `producer_commit` in `inputs.json` differs.
- 18 of 31 frozen payloads differ: logistic and MLP weights, thresholds and
  saved scores. Threshold differences are 0 to 3.0e-4 (largest
  `teammate_logreg`). Every integer in the selection and historical
  records is identical. Point AP differs by at most 9.8e-5, so every value
  reported to three decimals is unchanged.
- S3 stops by design: `_s2_artifacts` in `src/pitstop/s3.py` requires the S2
  `inputs.json` and `models.json` to be byte-identical to `TRACKED_S2`.

## 1. Bind S3 to an S2 record from the config (small code change)

Move the two `TRACKED_S2` paths into `configs/v2/s3.yaml` (for example
`s2_record: {inputs: ..., models: ...}`), defaulting to the current S2
files so existing behaviour is unchanged. Add a focused test in
`tests/test_s3.py` that a mismatching record is still refused. Keep the
byte-identity check itself.

Create `reports/single-driver-v2/U2/` with byte copies of the reproduced
S2 `inputs.json`, `models.json`, `selection.json` and `historical/comparison.json`.
Point a new config `configs/v2/s3-u2.yaml` (identical to `s3.yaml` except
`s2_record`) at those copies. Write its S3 outputs to
`data/processed/v2/s3` and `runs/v2/s3`. Then run, offline, with
`OMP_NUM_THREADS=1`: `pitstop.s3 prepare`, `smoke` and `fit` on that
config. If the runner needs a `--config` option, add one with a test.

## 2. Compare with the tracked records

Write `reports/single-driver-v2/U2-reproduction.json` covering S2 and S3:
for every tracked payload, the tracked hash, the reproduced hash and `match`.
For each model also give the tracked and reproduced threshold, 2024 AP and
F1, and 2024 episode counts (and for S2 the 2025 rounds 1–12 values).

**Acceptance (replaces the earlier 1e-6 rule):** inputs match byte for
byte, except `producer_commit` and fields that derive from changed code
hashes. Every count and key is identical. Thresholds, AP and F1 agree when
rounded to the three decimals used in the reports. If this holds, the
reproduced files are frozen and the numeric differences are recorded as
platform-level floating-point variation. Otherwise stop and report.

## 3. Freeze (gate b)

1. Change `Status: PROPOSED` to `Status: AGREED` in the U1 protocol, applying
   only the amendments recorded in PROJECT_STATE.md. In section 3, note
   that the frozen thresholds are the reproduced values from
   `U2-freeze.json`. Keep the original values as history.
2. `reports/single-driver-v2/U2-freeze.json` with:
   - the SHA-256 of the agreed protocol and the application code SHA;
   - candidate and comparators: `traffic_logreg`, `focal_logreg`,
     `all_driver_logreg`; constant descriptive only;
   - for each, the exact reproduced threshold and its config, model file,
     scaler and input-bundle hashes;
   - the primary measure, false-alarm limit, comparisons, interval level,
     bootstrap draws and seed, success/tie/failure rules, the fixed test
     race list from `manifests/splits.json` and the no-extension rule.
3. Package `runs/v2/s2/`, `runs/v2/s3/`, `data/processed/v2/s2/` and
   `data/processed/v2/s3/` as `runs-v2-s2s3.tar.gz` with a `.sha256` file
   outside the repository. Record the archive hash in the freeze file and
   PROJECT_STATE.md. Do not publish the release. Give the human the paths
   and the `gh release create` command.

## Allowed changes and acceptance

- Allowed: `src/pitstop/s3.py` (record binding and optional `--config`
  only), `tests/test_s3.py`, `configs/v2/s3.yaml`, `configs/v2/s3-u2.yaml`,
  `reports/single-driver-v2/U2/`, `U2-reproduction.json`, `U2-freeze.json`,
  the U1 protocol status and section 3 note, and PROJECT_STATE.md. Never
  commit runs or data.
- Record elapsed time and peak memory if available. Run Ruff lint and
  format checks, `git diff --check` and the offline test suite with
  `OMP_NUM_THREADS=1`. Open one PR and observe CI. Update PROJECT_STATE.md
  with the reproduction outcome, the archive hash and the next brief (U3:
  the single-run test runner and timely-rate bootstrap, tested without test
  data; scoring needs a separate D4 approval).
- If you stop early, still report what ran, what failed and the exact
  message, and update PROJECT_STATE.md on a branch.
