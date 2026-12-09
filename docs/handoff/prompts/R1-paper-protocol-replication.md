TASK R1 — Replicate the protocol of Sasikumar et al. (2025) on our data

Launch after D1 is merged. Read AGENTS.md, PROJECT_STATE.md, D2, D3, D6,
D7, D8 and the "Optional" section of [decisions](../../decisions.md), and
the paper: Sasikumar A., Leema A. A., Balakrishnan P., "Data-driven pit stop
decision support for Formula 1 using deep learning models", Frontiers in
Artificial Intelligence 8:1673148 (2025), doi:10.3389/frai.2025.1673148
(a PDF copy is outside the repository; ask the human if you need it).
Verify live Git and open PRs. Branch `codex/r1-paper-protocol` from updated
main. Work offline.

## Question

The paper reports per-lap F1 0.81 and AUC-PR 0.88 for a Bi-LSTM. Our
networks reach test AP about 0.11 and lap F1 about 0.19 (experiment 1). Is
the gap caused by the evaluation protocol rather than by weaker networks?
Add the paper's protocol elements one at a time on our data and measure
each step, on our split: the paper used 2020–2024 and tested on late 2024;
we shift the window by one season and test on 2025 rounds 13–24, so the
study also shows how the paper's protocol holds up in the following season
(arkregiel, 2026-12-09). It does not replicate the paper 1:1. This is a
protocol study, not a new candidate model: nothing here changes experiment
1 or 2.

## What the paper does (as we read it)

- Target `HasPitStop` on the lap itself: the row of lap t is positive when
  lap t is the in-lap, and its inputs include lap t (lap time, stint, tyre
  life). Our target is a tyre change on lap t+1 from what is known at the
  end of lap t.
- Test: the final eight races of 2024; training: the other races.
- Training: SMOTE with `sampling_strategy` 1.0 on the training data, class
  weights {0: 1, 1: 3}, a stratified random 20% validation split for early
  stopping, threshold from the validation precision–recall curve.
- Model (their Table 1): three stacked Bi-LSTM layers 256 → 128 → 64,
  dropout 0.2/0.3/0.3, recurrent dropout 0.2, dense sigmoid head; Adam
  5e-4, batch 32, up to 50 epochs, early stopping patience 5,
  ReduceLROnPlateau (patience 3, factor 0.5, min 1e-6); windows of 10 laps.
- Their Figure 7 places SMOTE and window creation before the
  train/validation/test split. The text says the test is the last eight
  races; both readings are covered below (R3 and R4).

## Data block

The v1 split of `manifests/splits.json` and the v1 rows, eligibility,
inputs and windows of `data/processed/v1`:
- Train: 2022–2024. Validation (R0, R1): 2025 rounds 1–12.
- Test: 2025 rounds 13–24 (11 eligible races), read only after the gate
  below.

## Arms (each adds one element to the previous)

| Arm | Target | Training and validation | Model | Test rows |
| --- | --- | --- | --- | --- |
| R0 | ours, lap t+1 | v1: chronological validation, no SMOTE, no class weights | GRU, v1 final config, W = 15 | 2025 r13–24 |
| R1 | paper, in-lap t | as R0 | as R0 | as R0 |
| R2 | paper | stratified random 20% validation windows from train races, SMOTE 1.0 on training windows, class weights 1:3, threshold from validation PR curve | as R0 | as R0 |
| R3 | paper | as R2 | paper Bi-LSTM, W = 10, paper optimizer settings | as R0 |
| R4 | paper | as R3, but SMOTE and a stratified random 80/20 split are applied to all windows of 2022–2025, so test windows come from the same races as training windows | as R3 | random 20% |

- R0 is not refitted: it is experiment 1's frozen GRU (seeds 42–44,
  `reports/test-v1-freeze.json`) scored from its saved test predictions
  and frozen thresholds, after the hash and AP-reproduction checks of
  `n1_v1.v1_runs`. Its numbers must equal `reports/test-v1.md`.
- R2 and R3 draw their random validation windows from the 2022–2024 races
  only.
- Paper target: for each (race, driver) the row of lap t is positive when
  our label of lap t−1 is positive (lap t is the in-lap). Rows without a
  lap t−1 row are dropped. Inputs stay the v1 inputs of lap t (they include
  lap t's lap time, which is an in-lap). Report the positive rate and the
  mean `lap_time_rel` of positive and negative rows for both targets.
- SMOTE: implement it in the new module with numpy and scikit-learn
  `NearestNeighbors` (k = 5, interpolation between a minority window and a
  random minority neighbour, on flattened windows; padding flags of the
  synthetic window copied from the source window). Do not add a dependency:
  `uv.lock` is bound by earlier freezes.
- Bi-LSTM: a new small `nn.Module` in the new module. Do not edit
  `models/rnn.py` or any other frozen file. Recurrent dropout may be
  replaced by dropout between layers (PyTorch has none); say so.
- Seeds 42, 43, 44 for R1–R4: 12 fits. If one fit runs longer than 45
  minutes on CPU, stop and report the timing before continuing.

## Test gate

Fit R1–R3 and choose their thresholds without any 2025 round 13–24 row.
Write `reports/paper-replication/R1-freeze.json` (config, code, model and
threshold hashes) and commit it, then stop and ask a human for approval
of one scoring. Record the approval in
`reports/paper-replication/R1-approval.json` bound to the freeze hash, then
fit R4 and score all arms once; a single-use marker refuses a second run.
R4 trains on test-race windows by design; it is scored only after the
approval.

## Metrics and report

- For every arm and seed on its test rows: precision, recall and F1 at the
  arm's threshold, ROC-AUC, AUC-PR (as in the paper) and AP (ours). Race
  bootstrap 95% intervals (B = 1000, seed 42) for R0–R3; row bootstrap for
  R4 and say why. Seed means. Also report R1–R3 on validation (2025
  rounds 1–12 for R1; the random validation windows for R2–R3) next to
  test, to show how much of the validation level survives in the later
  races.
- A step table: change of seed-mean F1 and AUC-PR from each arm to the
  next, so the effect of each element is visible.
- D8: values above 0.6 are expected in some arms. Here they do not stop the
  task; they are the measured effect of the protocol. Report them plainly.
- `reports/paper-replication/R1.md` with the design, results, the step table
  and a plain-words section for the shared report (what inflates the paper's
  numbers and by how much on our data), plus byte copies of the result
  JSON. Every number in the report comes from those files.

## Acceptance

- Unit tests: paper-target shift, SMOTE (count, values between neighbours,
  no test rows used in R1–R3), the split builder (R1–R3 never see 2025
  rounds 13–24 before the gate; R4 only after it), the marker, Bi-LSTM
  output shape.
- Offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint and format,
  `git diff --check`; `n2a freeze-check` and `n2b freeze-check` still pass.
- Runs under `runs/r1/` (not committed); a release archive with a
  `.sha256` file, recorded in PROJECT_STATE.md.
- Allowed: new modules under `src/pitstop/`, `configs/r1.yaml`, their tests,
  `reports/paper-replication/`, PROJECT_STATE.md. One scoped PR; observe CI.
