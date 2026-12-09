TASK N1 — Repair experiment 2: neural networks for Verstappen

Read AGENTS.md, PROJECT_STATE.md, decisions, contracts, the
[single-driver plan](../../single-driver-v2.md) and the S2, S3, U1 and U4
reports in `reports/single-driver-v2/`. Verify live Git, open PRs and the
data-v1 snapshot before editing. Work on branch `codex/n1-verstappen-networks`
from updated main. Work offline.

## Goal

This is a neural-network course project. Experiment 2 froze and tested only
logistic regressions and a constant, which was wrong. On 2026-12-09
arkregiel set the goal of experiment 2:

- train the experiment 1 network architectures (MLP, GRU, TCN) for one
  driver, Max Verstappen, with information about the race situation from
  the whole field;
- compare them with the experiment 1 networks on Verstappen's laps, to see
  whether experiment 2 improves on experiment 1 and by how much.

There are no other models in N1: no logistic regression, LightGBM or
constant. Experiment 1 already reports those. The comparison is network
against the same network from experiment 1.

Experiment 1 (v1) is finished. Do not change its code paths, configs, runs,
reports or demo pack; only read its saved predictions and thresholds. Keep
every S2, S3, U1–U4 artifact and report as history; N1 adds new paths only.

## Data, target and blocks

- Same cohort, target, eligibility and race blocks as S2: Max Verstappen at
  Red Bull, tyre change on lap t+1 at cutoff `T = Time(t)`, D2/D3 rules.
  Fit 2022–2023, early stopping and thresholds on 2024.
- Add no new inputs. Every network uses the existing experiment 2 input
  bundle `traffic17`: the 15 v1 inputs plus the S3 race-situation block
  (`position_gain`, `nearby_rival_pits_2`), built by the existing S3 code
  from the full field. Reuse the frozen S3/U2 inputs and scaler where their
  hashes match; do not redefine any input.
- GRU and TCN get a window of W = 15 laps, t−14..t, of the same race and
  driver built from the scaled `traffic17` rows, with left zero-padding and
  an `is_pad` channel (18 channels), as in v1 `windows.py`. A window never
  crosses a race or driver boundary. Check that each window's last step
  equals the tabular row and that no window reads a lap after t.

## Models

| Experiment 2 (new, trained on Verstappen) | Compared with (experiment 1, saved) |
| --- | --- |
| MLP, `configs/mlp.yaml` | v1 MLP, seeds 42–44 |
| GRU, `configs/gru.yaml` | v1 GRU, seeds 42–44 |
| TCN, `configs/tcn.yaml` | v1 TCN, seeds 42–44 |

- Use the D6 v1 architectures and training settings unchanged, except
  input size, with training rows restricted to Verstappen. Fit seeds 42,
  43 and 44. Choose each run's stopping epoch and threshold on 2024 with the
  S2 rules (max 2024 lap F1, ties toward the larger threshold). Report every
  seed and the seed mean; never pick a seed by its score.
- For experiment 1, take the frozen v1 runs and thresholds from `runs/` and
  `reports/test-v1-freeze.json` unchanged and select their saved predictions
  on Verstappen's keys. Do not retrain or rescore v1.
- Write `configs/v2/n1.yaml` and use separate `data/processed/v2/n1/` and
  `runs/v2/n1/` paths. Start with a short CPU smoke fit and record elapsed
  time and peak memory. If a run is impractical locally use the
  [compute handoff](../COMPUTE.md).

## Development report and freeze

- On the 2024 keys report, per network and seed: AP with a 95% race
  bootstrap interval, lap F1 and the S2 episode metrics (timely, late,
  early, missed, false alarms per race, signed and absolute lap error).
  Apply the D8 leakage check first. Do not compare with v1 on 2024 or on
  2025 rounds 1–12: v1 trained on 2024 and chose its thresholds on rounds
  1–12, so those blocks favour v1.
- Write `reports/single-driver-v2/N1-protocol.md` and
  `reports/single-driver-v2/N1-freeze.json` before any 2025 score is read.
  Reuse the agreed U1 rules: primary measure is the timely rate under at
  most 0.5 false alarms per race, paired race bootstrap at 97.5%, same draws
  and seed. The three comparisons are N1 network minus the same v1 network
  (seed means) on identical Verstappen keys of the test block; report
  common-key counts and any keys present in only one of them. The freeze
  file holds the hashes of configs, inputs, scaler, model files and
  thresholds, and the v1 run ids and thresholds used.
- Write `reports/single-driver-v2/N1.md` with the 2024 results and a short
  section for the shared report.

## Locked test: stop at the gate

The comparison with experiment 1 is made on 2025 rounds 13–24, the only
block that neither side used for training or thresholds. Do **not** read
or score it before approval. After the freeze and the 2024 report, stop and
ask the human for explicit approval to score the frozen N1 networks once on
the test block. If approval is given in the chat, record it in
`reports/single-driver-v2/N1-approval.json` (who, when, freeze hash) and
reuse the U3 one-shot marker pattern under `runs/v2/n1/`. Then run the
three comparisons and add the result to N1.md. The report must say that
the team had seen the v1 test results on these races and that U4 scored
the logistic models there, so it is not an untouched estimate.

## Allowed changes and acceptance

- Allowed: a new `src/pitstop/n1.py` (with any small shared helper it
  needs), `tests/test_n1.py`, `configs/v2/n1.yaml`, the N1 reports above
  and PROJECT_STATE.md. No dashboard changes in this task; a follow-up
  brief rebuilds the Verstappen tab around the networks and the experiment
  1 comparison. Never commit runs or data; package `runs/v2/n1/` and
  `data/processed/v2/n1/` outside the repository with a `.sha256` file and
  give the human the `gh release create` command.
- Run offline pytest (`OMP_NUM_THREADS=1` on macOS for the full run, as
  established), Ruff lint/format, CLI help and `git diff --check`. Open one
  scoped PR, observe CI and update PROJECT_STATE.md with real checks, refs,
  results and the next prompt. Every number in reports must come from
  files in `runs/` or `reports/`.
