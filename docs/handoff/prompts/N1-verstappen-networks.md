TASK N1 — Neural networks for Verstappen with full-field race context

Read AGENTS.md, PROJECT_STATE.md, decisions, contracts, the
[single-driver plan](../../single-driver-v2.md) and the S2, S3, U1 and U4
reports in `reports/single-driver-v2/`. Verify live Git, open PRs and the
data-v1 snapshot before editing. Work on branch `codex/n1-verstappen-networks`
from updated main. Work offline.

## Why

This is a neural-network course project. Experiment 2 froze and tested only
logistic regressions (`traffic_logreg`, `focal_logreg`, `all_driver_logreg`)
and a constant. That does not match the project's purpose. On 2026-12-09
arkregiel directed that experiment 2 be corrected: the main models predicting
Verstappen's tyre changes are the three experiment 1 network architectures,
and they use the race situation from the whole field, not only Verstappen's
own tyre age and SC/VSC. Logistic regression, LightGBM and the constant are
comparison baselines only. The course supervisor suggested this direction
on 2026-12-01 ([handoff](../HANDOFF.md#current-human-direction)).

Experiment 1 (v1) is finished. Do not change its code paths, configs, runs,
reports or demo pack. Keep every S2, S3, U1–U4 artifact and report as
history; N1 adds new paths only.

## Data, target and blocks

- Same cohort, target, eligibility and race blocks as S2: Max Verstappen at
  Red Bull, tyre change on lap t+1 at cutoff `T = Time(t)`, D2/D3 rules.
  Fit 2022–2023, early stopping and thresholds on 2024.
- One input bundle `context21` for every model, in this order: the 15 v1
  inputs, the S2 teammate block (`teammate_pit_2`,
  `teammate_history_available`), the S3 history block (`confirmed_changes`,
  `laps_since_change`) and the S3 traffic block (`position_gain`,
  `nearby_rival_pits_2`). Reuse the S2/S3 feature code; do not redefine any
  input. Scale on the exact 2022–2023 focal training keys only.
- Sequence models get a window of W = 15 laps, t−14..t, of the same race
  and driver built from the scaled `context21` rows, with left zero-padding
  and an `is_pad` channel (22 channels), as in v1 `windows.py`. A window
  never crosses a race or driver boundary. Repeat the 200 seeded real
  full-field cutoff checks for all 21 inputs and check that each window's
  last step equals the tabular row.

## Models

Use the D6 v1 architectures and training settings unchanged, except input
size, with training rows restricted to Verstappen:

| Role | Model | Config source |
| --- | --- | --- |
| Main | MLP | `configs/mlp.yaml` |
| Main | GRU | `configs/gru.yaml` |
| Main | TCN | `configs/tcn.yaml` |
| Baseline | Logistic regression | `configs/logreg.yaml` |
| Baseline | LightGBM | `configs/lightgbm.yaml` |
| Baseline | Constant (train prevalence) | `configs/constant.yaml` |

- Fit networks with seeds 42, 43 and 44 and the deterministic baselines
  once. Choose each run's stopping epoch and threshold on 2024 with the S2
  rules (max 2024 lap F1, ties toward the larger threshold). Report every
  seed and the seed mean; never pick a seed by its score.
- Write `configs/v2/n1.yaml` and use separate `data/processed/v2/n1/` and
  `runs/v2/n1/` paths. Start with a short CPU smoke fit and record elapsed
  time and peak memory. If a run is impractical locally use the
  [compute handoff](../COMPUTE.md).

## Reporting on 2024 and freeze

- On the 2024 development keys report, per model: AP with a 95% race
  bootstrap interval, lap F1, the S2 episode metrics (timely, late, early,
  missed, false alarms per race, signed and absolute lap error) and paired
  intervals for each network minus logistic regression and minus LightGBM.
  Apply the D8 leakage check first.
- Write `reports/single-driver-v2/N1-protocol.md` (models, inputs, the U1
  primary measure: timely rate under at most 0.5 false alarms per race,
  comparisons at 97.5%, bootstrap draws and seed) and
  `reports/single-driver-v2/N1-freeze.json` with the hashes of configs,
  inputs, scalers, model files and thresholds, before any 2025 score is
  read.
- Then score the frozen models once on 2025 rounds 1–12 (the S2
  historical block) as descriptive evidence, and write
  `reports/single-driver-v2/N1.md` with all results, per-race counts and a
  short section for the shared report.

## Locked test: stop at the gate

Do **not** read or score 2025 rounds 13–24. After the freeze and the
historical report, stop and ask the human for explicit approval to score
the frozen N1 models once on the test block. If approval is given in the
chat, record it in `reports/single-driver-v2/N1-approval.json` (who, when,
freeze hash) and reuse the U3 one-shot marker pattern under
`runs/v2/n1/`. The report must say that this block was already scored for
the U4 logistic models and that the team had seen the v1 test results on
these races, so it is not an untouched estimate.

## Allowed changes and acceptance

- Allowed: a new `src/pitstop/n1.py` (with any small shared helper it
  needs), `tests/test_n1.py`, `configs/v2/n1.yaml`, the N1 reports above
  and PROJECT_STATE.md. No dashboard changes in this task; a follow-up
  brief will add the networks to the Verstappen tab. Never commit runs or
  data; package `runs/v2/n1/` and `data/processed/v2/n1/` outside the
  repository with a `.sha256` file and give the human the
  `gh release create` command.
- Run offline pytest (`OMP_NUM_THREADS=1` on macOS for the full run, as
  established), Ruff lint/format, CLI help and `git diff --check`. Open one
  scoped PR, observe CI and update PROJECT_STATE.md with real checks, refs,
  results and the next prompt. Every number in reports must come from
  files in `runs/` or `reports/`.
