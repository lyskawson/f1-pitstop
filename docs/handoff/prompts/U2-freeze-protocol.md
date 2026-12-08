TASK U2 — Reproduce the S2/S3 artifacts and freeze the agreed protocol

Read AGENTS.md, PROJECT_STATE.md, the amended
[U1 protocol](../../../reports/single-driver-v2/U1-protocol.md), and the S2/S3
reports and tracked JSON in `reports/single-driver-v2/`. Verify live Git and
open PRs. Create the branch `codex/u2-freeze` from updated main.

The S2/S3 runs and processed inputs were never shared. Only their hashes
are tracked. arkregiel decided on 2026-12-08 to regenerate them here with
the unchanged S2/S3 code instead of waiting for the original machine.
Code, configs and `uv.lock` are unchanged since S3 (`ba12e32`).

The test block is 2025 rounds 13–24 (the v1 test split). It stays locked:
read no test labels, predictions or metrics. S2 `historical` scores only
2025 rounds 1–12, which are already seen. Make no new modelling choices.

## 1. Reproduce

Follow the reproduction sections of [S2](../../../reports/single-driver-v2/S2.md)
and [S3](../../../reports/single-driver-v2/S3.md) on the verified
`data/raw/v1` snapshot, offline, with `OMP_NUM_THREADS=1`:

```sh
uv sync --locked --extra train --group app
uv run --offline --no-sync pitstop verify-data --manifest data/raw/v1/manifest.json
export OMP_NUM_THREADS=1
uv run --offline --no-sync python -m pitstop.s2 prepare
uv run --offline --no-sync python -m pitstop.s2 fit
uv run --offline --no-sync python -m pitstop.s2 historical
uv run --offline --no-sync python -m pitstop.s3 prepare
uv run --offline --no-sync python -m pitstop.s3 smoke
uv run --offline --no-sync python -m pitstop.s3 fit
```

If a runner refuses because a tracked copy differs, stop and report the
exact message. Do not edit code, configs or tracked JSON to make it pass.

## 2. Compare with the tracked records

Write `reports/single-driver-v2/U2-reproduction.json` with, for every
payload hashed in `S2-inputs.json`, `S2-models.json`, `S2-historical.json`,
`S3-inputs.json` and `S3-models.json`: the tracked hash, the reproduced hash
and `match`. For each model, also compare the threshold, 2024 AP and F1,
and the 2024 episode counts with the tracked values.

- **All hashes match:** the original artifacts are reproduced exactly.
- **Some differ:** report which, and whether thresholds, 2024 metrics and
  episode counts agree (to 1e-6 for numbers, exactly for counts). Freeze
  the reproduced files only if all of these agree, and record the
  difference as a platform-level reproduction note. Otherwise stop and
  report before freezing.

## 3. Freeze (gate b)

1. Change `Status: PROPOSED` to `Status: AGREED` in the U1 protocol, applying
   only the amendments recorded in PROJECT_STATE.md.
2. `reports/single-driver-v2/U2-freeze.json` with:
   - the SHA-256 of the agreed protocol and the application code SHA;
   - candidate and comparators: `traffic_logreg`, `focal_logreg`,
     `all_driver_logreg`; constant descriptive only;
   - for each model the threshold and the config, model file, scaler and
     input-bundle hashes of the files being frozen (reproduced or original);
   - the primary measure, false-alarm limit, comparisons, interval level,
     bootstrap draws and seed, success/tie/failure rules, the fixed test
     race list from `manifests/splits.json` and the no-extension rule.
3. Package `runs/v2/s2/`, `runs/v2/s3/`, `data/processed/v2/s2/` and
   `data/processed/v2/s3/` as `runs-v2-s2s3.tar.gz` with a `.sha256` file
   outside the repository. Record the archive hash in the freeze file and
   PROJECT_STATE.md. Do not publish the release yourself. Give the human
   the paths and the `gh release create` command.

## Allowed changes and acceptance

- Allowed: the U1 protocol status, `U2-reproduction.json`, `U2-freeze.json`
  and PROJECT_STATE.md. No source, config, test, contract or decision
  change. Never commit runs or data.
- Record elapsed time and peak memory if available. Run Ruff lint and
  format checks, `git diff --check` and the offline test suite with
  `OMP_NUM_THREADS=1`. Open one PR and observe CI. Update PROJECT_STATE.md
  with the reproduction outcome, the archive hash and the next brief (U3:
  the single-run test runner and timely-rate bootstrap, tested without test
  data; scoring needs a separate D4 approval).
