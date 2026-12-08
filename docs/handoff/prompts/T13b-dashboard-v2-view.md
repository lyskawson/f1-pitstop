TASK T13b — Dashboard view for the experiment 2 Verstappen test     Owner: C

Read AGENTS.md, PROJECT_STATE.md, decisions D11, `docs/contracts.md`
("evaluate → dashboard"), `docs/runbook.md`, `app/streamlit_app.py`,
`tests/test_app.py`, the [T13a brief](T13a-dashboard-views.md), and
[U4.md](../../reports/single-driver-v2/U4.md) with `U4-test.json`. Verify live
Git and open PRs. Create the branch `codex/t13b-dashboard-v2` from main.

Restore the test outputs if they are missing: download release
[`runs-v2-s2s3`](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v2-s2s3),
check `runs-v2-u3.tar.gz` against its `.sha256` file and extract it at the
repository root (`runs/v2/u3/test/`).

## Outcome

The dashboard gains a fourth tab, "Verstappen (exp. 2)". It shows the single
experiment 2 test on 2025 rounds 13–24 from a small committed pack. The app
still reads only precomputed files: no `pitstop`, torch, sklearn, lightgbm
or fastf1 import, and no training or evaluation in the app.

## 1. Export a v2 demo pack (`demo/v2/`)

Add a small exporter, for example `src/pitstop/demo_v2.py` run as
`python -m pitstop.demo_v2`. It writes:

- `predictions.parquet`: the U4 test predictions of the four models
  (`traffic_logreg`, `focal_logreg`, `all_driver_logreg`, `constant`), copied from
  `runs/v2/u3/test/*.parquet` with a `model` column and the existing key,
  `y`, `sc`, `vsc`, `special_tyre_rule`, `score` and `target_lap` columns.
- `thresholds.json`: the frozen thresholds from `U2-freeze.json`.
- `episodes.parquet`: one row per alert episode and per labelled stop:
  model, race, alert lap, matched stop lap, offset and class (timely, early,
  late, false alarm, missed). Take it from `U4-test.json` if per-race
  episodes are there. Otherwise derive it from the saved test predictions
  with the frozen `s2_metrics.alert_timing`, and fail unless the totals
  equal `U4-test.json` exactly (alerts, detected, missed, timely, early,
  late, false alarms per model). This re-reads the single approved run; it
  is not a new evaluation.
- `metrics.json`: per model, copied from `U4-test.json` with no
  recomputation: the primary timely rate, false alarms per race, both
  comparisons with outcome and 97.5% interval, overall AP/F1 with 95%
  intervals, and eligibility counts.
- `metadata.json`: event names from `data/raw/v1/events.json`, the source
  SHA-256 of `U4-test.json`, `U2-freeze.json` and the release archive, and
  the application commit.

Keep the pack small (tens of KB) and commit it. Verify it is reproducible
byte for byte on a second export. Do not change `docs/contracts.md` or
`contracts.py`. Document the v2 pack in `docs/runbook.md`. If you find
that a contract change is unavoidable, stop and report.

## 2. The tab

- Race selector over the 11 eligible races (event names). A model
  multiselect, defaulting to the candidate and the Verstappen comparator.
- Altair chart: score per lap for the selected models with each model's
  threshold, real tyre changes marked at their lap, alerts coloured by
  class (timely, late, early, false). Shade SC/VSC laps. Flag Qatar as a
  special-rule race.
- Under the chart, a compact table for the race: per model, stops,
  detected, timely, late and false alarms.
- A summary block from `metrics.json`: timely 3/3/1 of 16, both
  comparisons with their 97.5% intervals and the word **tie**, false
  alarms per race. Caption, in English like the rest of the app: a tie
  means no measurable difference; thresholds were frozen on 2024; this is
  the one approved test run; and the residual risk stated in U4.
- A missing or inconsistent `demo/v2/` shows `st.info`/`st.error` in this
  tab only. The other three tabs keep working unchanged.

## Tests and acceptance

- Offline AppTest with a synthetic v2 pack: the tab renders; changing the
  race and models works; a missing pack shows the message while the other
  tabs still render. Exporter test on synthetic inputs, including the
  totals check that fails on a mismatch.
- Allowed changes: `app/streamlit_app.py`, `app/requirements.txt` only if
  needed, `tests/test_app.py`, new `src/pitstop/demo_v2.py` and its test,
  `demo/v2/`, `docs/runbook.md`, `reports/T13b.md` and PROJECT_STATE.md. No
  change to frozen S2/S3/U3 code or other contracts.
- Run Ruff lint and format checks, `git diff --check` and the offline test
  suite with `OMP_NUM_THREADS=1`. Launch the app locally once
  (`uv run streamlit run app/streamlit_app.py`), take screenshots of the new
  tab for two races including Qatar, and save them under `reports/T13b/`.
  Open one PR, observe CI and update PROJECT_STATE.md.
