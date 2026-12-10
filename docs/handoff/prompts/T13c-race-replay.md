TASK T13c — Race replay with Verstappen's experiment 2 predictions (fast variant)

Revised on 2026-12-10 for experiment 2 (N2) and the D1/D2 dashboard. Read
AGENTS.md, PROJECT_STATE.md, the [runbook](../runbook.md) D1 and D2
sections, `app/streamlit_app.py`, `src/pitstop/dashboard_packs.py`,
`tests/test_app.py` and [N2.md](../../reports/experiment2-n2/N2.md).
Verify live Git and open PRs. Branch `codex/t13c-race-replay` from updated
main. Work offline. Nothing is trained, scored or re-evaluated.

## Outcome

A fifth dashboard tab, **Odtworzenie wyścigu**, after the existing four,
which do not change. The user picks one of the 11 test races (2025
rounds 13–24) and plays it back: every car is a dot on a neutral track
loop, with adjustable speed. Beside it, Verstappen's experiment 2
predictions appear at the moment they would have been known. Fast variant
(arkregiel, 2026-12-08): no new data download, no X/Y telemetry, no real
circuit map. The app still evaluates nothing and imports no `pitstop`,
torch, sklearn or fastf1. All user-facing text in Polish.

## 1. Replay pack (`demo/replay/`)

A new exporter module (for example `src/pitstop/dashboard_replay.py`)
writes, for the 11 test races of `demo/exp2/metadata.json`, one row per
driver and lap from `data/raw/v1/laps.parquet` (read with a race filter):
`race_id`, `driver_number`, `driver_id` and `team_id` (from
`manifests/driver-team-v1.csv`), a three-letter label derived from
`driver_id` (for example `max-verstappen` → `VER`; document collisions),
`lap_number`, lap end `Time` and `LapTime` in seconds, `Position`,
`PitInTime`, `PitOutTime`, `Compound` and `TrackStatus`. Add each race's
start time (earliest lap-1 start, `Time − LapTime`). Where `LapTime` is
missing, fall back to the previous lap end and record every fallback in
`metadata.json`. Export reproducibly; record source and payload SHA-256 in
`metadata.json`; report the size and keep it under 3 MB.

## 2. Position model (documented approximation)

- A car's race distance at time τ is its completed laps plus the fraction
  of the current lap, interpolated linearly between its previous and next
  lap end times, mapped to a point on one fixed closed loop (for example a
  rounded stadium shape) parametrised by arc length, the same for every
  circuit.
- The pit lane is a short segment beside the start/finish straight; a car
  between `PitInTime` and `PitOutTime` sits there.
- A car disappears after its last recorded lap. Lapped cars trail on the
  loop.
- A caption says: positions are interpolated from lap end times, not real
  telemetry, and the loop is not the real circuit.

## 3. Player (one self-contained component)

`streamlit.components.v1.html` with the race data embedded as JSON and
plain JavaScript on SVG or canvas. No external CDN or network request.
Controls: play/pause, speed (for example 1×, 5×, 20×, 60× race time), a
scrubber over race time; the current lap and race time are shown. Dots
use a team colour from a small fixed palette and the three-letter label;
Verstappen is highlighted. The animation runs in the browser, so playback
does not trigger Streamlit reruns.

## 4. Predictions beside the track (causal display)

Controls outside the player: race, stage (A or B), network (MLP, GRU,
TCN) and seed (default 42), the same choices as the Eksperyment 2 tab.
Use only `demo/exp2/` (scores, frozen thresholds, episodes); compute no
metric.

- The score for target lap t+1 appears only once Verstappen's lap t has
  ended in the replay. Show the scores so far as a growing line, the
  frozen threshold, and an alarm badge when the score crosses it.
- When the real tyre change happens, mark it. Show the alarm's class from
  `demo/exp2/episodes.parquet` (na czas, spóźniony, za wcześnie, fałszywy
  alarm, przegapiony) only after the change or the race end, so the replay
  does not reveal the outcome early.
- SC/VSC periods from `TrackStatus` are shown on the timeline.

## Tests and acceptance

- Exporter tests on synthetic laps: start time, missing-`LapTime`
  fallback, retirements, pit windows, the race filter, labels and
  reproducibility; refusals for a race outside the 11 and a changed source
  hash.
- A pure-Python test of any interpolation done in Python. AppTest: the tab
  renders on a synthetic pack, its controls work, and a missing or
  tampered `demo/replay/` shows a message in this tab only while the other
  four tabs still render.
- Screenshots of the replay at three moments of one race (start,
  Verstappen's stop, late race) in `app/screenshots/` and in the PR; a
  short GIF if practical.
- Offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint and format,
  `git diff --check`; the `n2a`, `n2b` and `r1` freeze-checks still pass.
  Update the runbook app section and PROJECT_STATE.md. One scoped PR;
  observe CI.
- Allowed: `app/`, the new exporter module and its tests, `demo/replay/`,
  `docs/runbook.md`, PROJECT_STATE.md. No new runtime dependency unless
  unavoidable; if one is, add it to the `app` group and regenerate
  `app/requirements.txt`. No change to contracts, frozen files or the
  existing packs.
