TASK D1 — Rebuild the dashboard around the two experiments

Launch only after N2b's test results are merged. Read AGENTS.md,
PROJECT_STATE.md, D11 and D13 in [decisions](../../decisions.md), the
[runbook](../../runbook.md) app sections, `reports/test-v1.md` and
`reports/experiment2-n2/N2.md`. Verify live Git and open PRs. Branch
`codex/d1-dashboard` from updated main. Work offline.

## Purpose and audience

The team uses the dashboard to check that results are sound, and presents
it to the course supervisor to discuss them. It must be readable without
the reports: every view says in one or two sentences what it shows. The
app reads precomputed packs only and computes no metric.

## Language

All user-facing text in Polish. Code, identifiers and docs stay in English.

## Structure (three tabs, in this order)

1. **Start.** What is predicted (a tyre change on lap t+1 from what is known
   at the end of lap t), the two experiments in two or three sentences each,
   and one legend for all charts (score line, dashed threshold, red real
   tyre changes, orange SC/VSC bands, alarm diamonds: on time, late, early,
   false alarm). A small table comparing experiment 1 and experiment 2 on
   Verstappen's test laps, copied from N2.md values (no chart).
2. **Eksperyment 1 — cała stawka (baseline).** All 11 test races of 2025
   rounds 13–24, all drivers. Controls inside the tab: race, driver, model,
   seed (default 42, changeable). Chart as below. A field heatmap for the
   chosen race and model. A results table of all v1 models over the test
   with a caption saying what each column measures.
3. **Eksperyment 2 — Verstappen.** The N2 networks on the same 11 races.
   Controls: race, stage (A: all drivers with race situation; B: fine-tuned
   for Verstappen), network, seed (default 42, changeable). Chart as below,
   per-race counts and a table over all test races per network and seed.

No shared controls above the tabs. Remove the U4 logistic view and the N1
view from the app; they stay in the reports.

## Chart (both experiments)

- Top panel: score per lap at the target lap, the frozen threshold, real
  tyre changes, SC/VSC bands, alarm diamonds coloured by class with
  tooltips.
- Bottom panel sharing the lap axis: tyre degradation for the chosen
  driver: tyre age in laps and the `stint_deg` input, unscaled, so the
  build-up to each stop is visible next to the predictions.

## Packs

- Export a new pack for experiment 1 with all 11 test races, from the
  frozen v1 runs (`reports/test-v1-freeze.json`), and a pack for N2 from the
  N2 test run. Both carry the unscaled tyre age and `stint_deg` per row and
  alert episodes computed by the exporter from saved predictions and frozen
  thresholds with the S2 alert-timing code; totals must equal the values in
  the reports exactly. Record source hashes and payload hashes in
  `metadata.json`. Keep each pack small; report its size.
- Remove `demo/v2/` and `demo/n1/` from the app's inputs. Keep or delete the
  directories as the runbook then describes; do not lose any report.

## Acceptance

- AppTest tests for each tab: renders, controls change the chart, missing or
  inconsistent packs show a message in that tab only, the seed control
  works. Exporter tests for totals, hashes and refusals.
- Screenshots of the three tabs (one race in each experiment) in the PR.
- Run offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint/format and
  `git diff --check`. Update the runbook app sections and PROJECT_STATE.md.
  Open one scoped PR and observe CI.
- Allowed: `app/`, new exporter modules under `src/pitstop/`, their tests,
  `demo/`, `docs/runbook.md`, PROJECT_STATE.md.

The race replay ([T13c](T13c-race-replay.md)) comes after D1 and will be
revised for experiment 2 then.
