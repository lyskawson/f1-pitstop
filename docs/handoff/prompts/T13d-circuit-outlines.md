TASK T13d — Real circuit outlines in the race replay

Read AGENTS.md, PROJECT_STATE.md, the [runbook](../runbook.md) T13c
section, `app/streamlit_app.py`, `src/pitstop/dashboard_replay.py` and
`assets/circuits/manifest.json`. Verify live Git and open PRs. Branch
`codex/t13d-circuit-outlines` from updated main. Work offline: the outlines
are already in the repository. Nothing is trained or evaluated.

## Outcome

The Odtworzenie wyścigu tab draws each of the 11 test races on its real
circuit outline instead of the schematic loop. Everything else in the tab
(controls, predictions, causal display) stays as it is. The other four
tabs do not change.

## Source

`assets/circuits/` holds 11 GeoJSON LineStrings from
[bacinger/f1-circuits](https://github.com/bacinger/f1-circuits) at commit
`fda4a2f`, MIT licence (`LICENSE.md`, keep it), with SHA-256 hashes and the
race → circuit map in `manifest.json` (added by the orchestrator on
2026-12-10 at arkregiel's request). Verify the hashes before use.

## Mapping

- Project longitude/latitude to a flat x/y (equirectangular at the
  circuit's mean latitude is enough) and fit the SVG box keeping the
  aspect ratio.
- The line's first point is not documented as the start/finish line. For
  each circuit, record in a small tracked file (for example
  `assets/circuits/start_finish.json`) the index of the outline point at the
  start/finish line and the driving direction (as listed or reversed),
  with the public source you used for each (an official circuit map or
  similar; name it). Rotate the outline to start there.
- Keep the existing lap-fraction model: a car at fraction f of its lap is
  drawn at arc length f × outline length from the start/finish point. Say
  in the caption that the dots move at a constant speed along the lap,
  so their spot can differ from reality (corners), while order and gaps
  follow the lap times.
- Pit lane: keep a schematic segment drawn beside the start/finish
  straight, offset from the outline.

## Check

For each of the 11 circuits render a still image with the outline, the
start/finish marker and a direction arrow (for example under
`app/screenshots/circuits/`), and put them in the PR so a human can confirm
the start point and direction before merging. Also screenshots of the
replay at three moments of one race.

## Acceptance

- Tests: hash check and refusal of a changed file, projection and
  rotation on a synthetic outline (start point first, direction reversed
  when asked), arc-length placement (f = 0 at start/finish, f = 0.5 at half
  length), every test race has an outline and a start/finish entry; the
  existing replay and app tests still pass.
- Offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint and format,
  `git diff --check`; the `n2a`, `n2b` and `r1` freeze-checks still pass.
  Update the runbook T13c section and PROJECT_STATE.md. One scoped PR;
  observe CI.
- Allowed: `app/`, `src/pitstop/dashboard_replay.py` and its tests,
  `demo/replay/` (re-export if the pack carries the outlines),
  `assets/circuits/start_finish.json`, `docs/runbook.md`, PROJECT_STATE.md.
  Do not edit the GeoJSON files or the licence.
