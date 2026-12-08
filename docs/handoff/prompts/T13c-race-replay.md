TASK T13c — Race replay with live pit-stop predictions (fast variant)     Owner: C

Read AGENTS.md, PROJECT_STATE.md ("Planned finale: race replay"), D11,
`docs/runbook.md`, `app/streamlit_app.py`, `tests/test_app.py`,
`src/pitstop/demo_v2.py` and `reports/T13b.md`. Verify live Git and open
PRs. Create the branch `codex/t13c-race-replay` from main.

## Outcome

A fifth dashboard tab, "Race replay". The user picks one of the 11
experiment 2 test races and plays it back. Every car is a dot on a neutral
track loop, and the speed is adjustable. Alongside, Verstappen's pit-stop
predictions appear when they would have been known. arkregiel chose this
fast variant on 2026-12-08: no new data acquisition, no X/Y telemetry.
The app still evaluates nothing and imports no `pitstop`, torch, sklearn
or fastf1.

## 1. Replay pack (`demo/v2/replay.parquet` + metadata)

Extend the exporter (`src/pitstop/demo_v2.py`, or a sibling module) to
write, for the 11 eligible races in `demo/v2/metrics.json`, one row per
driver and lap from `data/raw/v1/laps.parquet`: `race_id`,
`driver_number`, `driver_id` and `team_id` (from
`manifests/driver-team-v1.csv`), `lap_number`, lap end `Time` and
`LapTime` (seconds), `Position`, `PitInTime`, `PitOutTime`, `Compound` and
`TrackStatus`. Add the race start time per race (the earliest lap 1 start,
`Time − LapTime`). Where `LapTime` is missing, fall back to the previous
lap end. Record every such fallback in the metadata. Keep the pack small,
export it reproducibly and record its SHA-256 in `demo/v2/metadata.json`.
Read only the 11 races, using a row filter.

## 2. Position model (documented approximation)

- A car's race distance at time τ is its completed laps plus the fraction
  of the current lap, interpolated linearly between its previous and next
  lap end times. Map that fraction to a point on a fixed neutral closed
  loop parametrised by arc length (for example a rounded stadium shape),
  identical for all circuits.
- Draw the pit lane as a short parallel segment beside the start/finish
  straight. A car between `PitInTime` and `PitOutTime` sits there.
- A car disappears after its last recorded lap (retirement or finish).
  Lapped cars simply trail on the loop.
- Show a caption in the tab: positions are interpolated from lap end times,
  not real telemetry, and the loop is not the real circuit.

## 3. Player (one self-contained component)

Use `streamlit.components.v1.html` with the race data embedded as JSON and
plain JavaScript on an SVG or canvas. Use no external CDN or network
request, so the component also works offline. Controls: play/pause, a
speed selector (for example 1×, 5×, 20×, 60× race time), and a scrubber
over race time. The current lap and race time are displayed. Dots use a
team colour from a small fixed palette and a three-letter label from
`driver_id`. Verstappen is highlighted. The animation runs in the
browser, so playback does not trigger Streamlit reruns.

## 4. Predictions alongside (causal display)

A panel beside the track for the selected model (default: the candidate;
the Verstappen comparator selectable):

- A score for target lap t+1 appears only once Verstappen's lap t has ended
  in the replay. Show a live line or sparkline of the scores so far, the
  frozen threshold, and an alert badge when the score crosses it.
- When the real tyre change happens, mark it. Show the alert's class from
  `demo/v2/episodes.parquet` (timely, late, early, false alarm, missed) only
  after the change or the race end, so the replay does not reveal the
  outcome early.
- Use only the values from `demo/v2/`; compute no metric.

## 5. Small clean-up

The selectors "Race" and "Model (run_id)" above the tabs belong to
experiment 1. Label them so, or move them into the experiment 1 tabs,
without changing those tabs' behaviour or their tests.

## Tests and acceptance

- Exporter tests on synthetic laps: start time, missing-`LapTime`
  fallback, retirements, pit windows, race filter and reproducibility.
- A pure-Python test of the interpolation used to build the embedded
  data, if any is done in Python. AppTest: the tab renders for a
  synthetic pack, and a missing `replay.parquet` shows a message in this
  tab only while the other four tabs still render.
- Allowed changes: `app/streamlit_app.py`, `tests/test_app.py`, the exporter
  and its test, `demo/v2/` (new replay files and updated metadata),
  `docs/runbook.md`, `reports/T13c.md` with screenshots under
  `reports/T13c/`, and PROJECT_STATE.md. No new runtime dependency unless
  unavoidable; if one is, add it to the `app` group and regenerate
  `app/requirements.txt`. No change to contracts or frozen S2/S3/U3 code.
- Run Ruff lint and format checks, `git diff --check` and the offline test
  suite with `OMP_NUM_THREADS=1`. Launch the app locally. Record screenshots
  of the replay at three moments of one race (start, Verstappen's stop,
  late race), and a short GIF if practical. Open one PR, observe CI and
  update PROJECT_STATE.md.
