Status: DRAFT (do not start before U1 gate b)

TASK U-acquire-2026 — human acquisition of the 2026 Race data

Only a human runs this task, after the 2026 season has ended, the team has
agreed the [U1 protocol](../../../reports/single-driver-v2/U1-protocol.md)
(gate a) and its freeze has merged (gate b). Agents never authenticate or
download. Do not open, plot or summarize 2026 laps, stops or results beyond
the verifier output. Rounds 13–24 of 2025 stay locked.

## Prerequisite code task (U-code-2026, separate PR)

The current tools cannot package 2026. A separate reviewed task must add,
with tests and without changing data-v1:

- The network fetch `notebooks/t0_fastf1_spike.py download` hard-codes
  `SEASONS = (2022, 2023, 2024, 2025)` and a 2022–2025 `SPECIAL` set.
- `pitstop download --from-cache --snapshot` requires exactly 2022–2025
  Race sessions (`src/pitstop/ingest.py`, config check and coverage checks),
  and `ingest.py` hard-codes the v1 `SPECIAL` race IDs. A 2026-only config
  and snapshot name are needed. Without flags, `pitstop download` is not
  implemented.
- New sources must carry a real `acquired_at_utc`. The null exception in
  `validate_source_acquisition` covers only the legacy 2022–2025 cache
  (`src/pitstop/contracts.py`). Any contract change needs a dedicated
  contract PR.
- The roster projection pins F1DB v2025.24.0 by SHA-256 (`F1DB_SHA256` in
  `notebooks/s1_cohort_audit.py`). A 2026 roster needs a newer pinned
  release and a new tracked file, for example `manifests/driver-team-2026.csv`.
- If FastF1 3.9 cannot load 2026 sessions, changing the pin is a D10
  decision change and needs human approval and a change-log entry.

## Human steps

1. Update main and install the locked environment:
   `uv sync --locked --extra train --group app`. Confirm FastF1 matches the
   D10 pin `>=3.9.0a0,<3.10` ([decisions D10](../../decisions.md#d10--environment)).
2. Log in with your own F1 TV Access (or higher) account, per D12 and the
   [runbook](../../runbook.md#fastf1-authentication):
   `uv run python -m fastf1 auth f1tv --authenticate`, then `--status`.
3. Fetch 2026 Race sessions only (no sprints, no telemetry) with the
   updated fetch command into `data/cache`. Rerun until the log reports
   `complete: true`.
4. Clear the login when finished: `uv run python -m fastf1 auth f1tv --clear`.
5. Package offline and verify, with the names chosen in U-code-2026, for
   example:

   ```sh
   uv run --offline --no-sync pitstop download --config configs/data-2026.yaml --from-cache --snapshot v2026
   uv run --offline --no-sync pitstop verify-data --manifest data/raw/v2026/manifest.json
   ```

6. Download the newer versioned F1DB CSV release, record its tag and
   SHA-256, and pass it to the roster task. Do not read results tables.
7. Publish the archive as release `data-v2026` with its `.sha256` file.
   Keep data-v1 unchanged.

## Check before sharing

- `verify-data` passes on a fresh extraction of the archive. The manifest
  reports every scheduled 2026 Race as loaded or lists the failure.
- Every source has a real UTC `acquired_at_utc`. The manifest records the
  FastF1 version and producing commit with a clean tree.
- The archive holds no token, cache, credential, log with account details
  or private path. Nothing from `data/` is committed.
- Record the archive SHA-256, release tag, F1DB tag and hash in the PR that
  adds the tracked manifest copy. Do not report any lap, stop or result
  observation.
