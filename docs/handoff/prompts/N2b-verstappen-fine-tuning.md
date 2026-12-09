TASK N2b — Experiment 2, Stage B: fine-tuning for Verstappen, then the one test

Read AGENTS.md, PROJECT_STATE.md, [D13](../../decisions.md#d13--experiment-2-design-n2),
the U1 rules in [N1-protocol.md](../../../reports/single-driver-v2/N1-protocol.md),
[N2a.md](../../../reports/experiment2-n2/N2a.md) and its freeze. Verify live Git,
open PRs and that N2a is merged. Branch `codex/n2b-fine-tuning` from updated
main. Work offline.

## Goal

Start from the frozen Stage A networks (chosen k) and fine-tune them on Max
Verstappen's rows. Then, after approval, score Stage A and Stage B once on
2025 rounds 13–24 and compare them with experiment 1.

## Fine-tuning

- Rows: Verstappen's v1 rows (race-specific roster identity, v1 eligibility),
  with the Stage A inputs, scaling and windows unchanged.
- Settings: the configs Stage A used and froze (the v1 final configs
  `configs/final/*.yaml`, as recorded in N2a-freeze.json), except learning
  rate (one tenth of that config's value) and no early stopping inside a fit;
  every layer trains. Fold pretraining (folds 1–3) uses the same configs.
  Seeds 42–44, each starting from the Stage A run with the same seed.
- **Leave-one-season-out folds** (D13). In each fold neither the pretrained
  network nor the fine-tuning has seen the validated season:

  | Fold | Pretraining (all drivers, fixed epochs) | Fine-tune on Verstappen | Validate on Verstappen |
  | --- | --- | --- | --- |
  | 1 | 2023, 2024, 2025 r1–12 | 2023, 2024, 2025 r1–12 | 2022 |
  | 2 | 2022, 2024, 2025 r1–12 | 2022, 2024, 2025 r1–12 | 2023 |
  | 3 | 2022, 2023, 2025 r1–12 | 2022, 2023, 2025 r1–12 | 2024 |
  | 4 | Stage A model (2022–2024) | 2022–2024 | 2025 rounds 1–12 |

  Folds 1–3 pretrain new all-driver networks with the Stage A settings and
  inputs (scaling fitted on that fold's pretraining rows) for the stopping
  epoch of the Stage A run with the same seed. Record that fold 4's Stage A
  stopping point was chosen on all-driver 2025 rounds 1–12, which include
  Verstappen's validation races. Never use test rows (2025 rounds 13–24) in
  any fold.
- Score every fold's validation rows after each fine-tuning epoch, 0 (no
  fine-tuning) to 30. For each network and seed choose the epoch count E with
  the highest AP on the pooled out-of-fold rows, then the threshold with the
  maximum pooled lap F1 at E, ties toward the larger threshold. E = 0 means
  fine-tuning did not help; report it as such.
- Final model: the Stage A network fine-tuned on Verstappen's 2022 to 2025
  rounds 1–12 rows for E epochs, with the fold threshold. Record that the
  threshold comes from the fold models.
- Report per network and seed: the pooled out-of-fold curves, E, threshold,
  AP, lap F1 and the U1 alert timing on the folds. Write
  `reports/experiment2-n2/N2b.md` and freeze everything in
  `reports/experiment2-n2/N2b-freeze.json` before any test read.

## Test protocol, written before the test

Write `reports/experiment2-n2/N2-test-protocol.md` and commit it with the
freeze. Comparisons, each per network and seed (same architecture and seed):

1. On Verstappen's test keys, U1 rules unchanged (timely rate, at most 0.5
   false alarms per race, paired race bootstrap at 97.5%, draws and seed of
   the U2 freeze): Stage B minus v1, Stage A minus v1, Stage B minus Stage A.
2. On all drivers' test rows, v1 rules: Stage A minus v1, paired race
   bootstrap of AP at 95%.

Secondary and descriptive: AP, lap F1, detected, timely, late, early and
false alarms per race; seed means. v1 values come from the frozen v1 runs
(`reports/test-v1-freeze.json`); reuse `src/pitstop/n1_v1.py` checks.

## Locked test: stop at the gate

Stop after the freeze and protocol and ask the human for explicit approval
to score Stage A and Stage B once on 2025 rounds 13–24. After approval,
record it in `reports/experiment2-n2/N2-approval.json` bound to both freeze
hashes, use a single-use marker under `runs/v2/n2/`, score, run the
comparisons and write the results into `reports/experiment2-n2/N2.md`.
State in the report that the team has seen v1, U4 and N1 results on these
races, so this is not an untouched estimate.

## Report material

N2.md gets a short section for the shared report, in plain words: Stage A
versus experiment 1 (does race situation help), Stage B versus Stage A
(does fine-tuning for one driver help), why cross-validation is used in
experiment 2 and not in experiment 1 (D13), the fold design and its
limits, and N1 and U4 as earlier attempts.

## Allowed changes and acceptance

- Allowed: new N2 modules under `src/pitstop/`, `tests/test_n2b.py`,
  `configs/v2/n2b.yaml`, `reports/experiment2-n2/` and PROJECT_STATE.md.
  Do not edit frozen earlier files. Never commit runs or data; package
  `runs/v2/n2/` outside the repository with a `.sha256` file and give the
  human the release command.
- Run offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint/format, CLI
  help and `git diff --check`. Open one scoped PR, observe CI and update
  PROJECT_STATE.md with real checks, refs, results and the next prompt.
  Every number must come from files in `runs/` or `reports/`.
