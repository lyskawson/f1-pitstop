TASK D2 — Add a dashboard tab for the paper-protocol comparison (R1)

Read AGENTS.md, PROJECT_STATE.md, the [runbook](../runbook.md) D1 section,
`app/streamlit_app.py`, `src/pitstop/dashboard_packs.py` and
[R1.md](../../reports/paper-replication/R1.md). Verify live Git and open
PRs. Branch `codex/d2-paper-tab` from updated main. Work offline. Nothing
is trained, scored or re-evaluated: the app reads a precomputed pack.

## Purpose

Show the supervisor, in one tab, why the paper reports F1 0.81 while our
networks reach about 0.19: when the question becomes "is this lap the
in-lap?", the stop is already visible in that lap's inputs (position lost
in the pit lane, raw lap time), so the score jumps exactly on the in-lap.

## Tab

A fourth tab after the existing three, in Polish: **Porównanie z
artykułem**. The other tabs do not change.

1. Two or three sentences: what the paper did (Sasikumar et al., 2025,
   Bi-LSTM, per-lap F1 0.81, AUC-PR 0.88), what we did (protocol elements
   added one at a time on our split, tested once on 2025 rounds 13–24),
   and the conclusion from R1.md.
2. The results table (arms R0–R4: what each adds, test rows, precision,
   recall, F1, AUC-PR, seed means) and the step table, copied from
   `R1-test.json`; values must equal R1.md. A caption per column. Note
   that R4 has other test rows (random windows of 74 races).
3. A simple bar chart of seed-mean F1 and AUC-PR per arm, from the pack.
4. Race view. Controls: race (11 test races), driver, arm (R0, R1, R1L, R2,
   R3, R3L; R4 is not shown here because its test rows are random windows),
   seed (default 42). One arm at a time, no overlay.
   - Top panel: the score on the lap it refers to (R0: lap t+1, the lap of
     the tyre change; paper arms: lap t, the in-lap), the arm's frozen
     threshold, red lines at the real in-laps, SC/VSC bands, alarm markers
     (score at or above threshold) coloured green when on the correct lap
     and black otherwise.
   - Bottom panel on the same lap axis: position and raw lap time in
     seconds for the chosen driver, so the in-lap's lost places and slow
     lap are visible next to the paper arms' spike.
   - A one-sentence caption: for R0 the score is known one lap before the
     in-lap; for the paper arms it is computed after the in-lap has ended.

## Pack

- `demo/r1/` exported from `runs/r1/test/*.parquet` (release `runs-r1`) by
  a new exporter function or module. R0–R3L only for the race view; seeds
  42–44; scores as float32. Thresholds from `R1-freeze.json` (R0 from the
  v1 freeze), checked against the frozen files.
- Unscaled position from the v1 rows and raw lap time from
  `data/raw/v1/laps.parquet` for the test races; SC/VSC from the v1 rows.
- Totals checks: per arm and seed, rows and positives equal `R1-test.json`;
  the results and step tables equal `R1-test.json`. Record source and
  payload hashes in `metadata.json`. Report the pack size and keep it
  under 3 MB.

## Acceptance

- AppTest: the new tab renders, controls change the chart, a missing or
  tampered `demo/r1/` shows a message in that tab only, the other three
  tabs still pass their tests. Exporter tests for totals, hashes and
  refusals.
- Screenshot of the new tab in `app/screenshots/` and in the PR.
- Offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint/format,
  `git diff --check`; `n2a`, `n2b` and `r1` freeze-checks still pass.
  Update the runbook app section and PROJECT_STATE.md. One scoped PR;
  observe CI.
- Allowed: `app/`, `src/pitstop/dashboard_packs.py` or a new exporter
  module, their tests, `demo/r1/`, `docs/runbook.md`, PROJECT_STATE.md.
