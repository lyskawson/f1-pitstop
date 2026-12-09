TASK N2a — Experiment 2, Stage A: networks on all drivers with race-situation inputs

Read AGENTS.md, PROJECT_STATE.md, [decisions](../../decisions.md) (D4–D8 and
especially [D13](../../decisions.md#d13--experiment-2-design-n2)), contracts,
the v1 [validation](../../../reports/validation-v1.md) and
[test](../../../reports/test-v1.md) reports and
[N1.md](../../../reports/single-driver-v2/N1.md). Verify live Git, open PRs and the
data-v1 snapshot before editing. Branch `codex/n2a-all-drivers` from updated
main. Work offline.

## Goal

Experiment 1 is the baseline. Stage A trains the v1 networks (MLP, GRU, TCN)
on all drivers exactly as in experiment 1, with two added race-situation
inputs. It answers: does the race situation around a driver improve the
networks? Its frozen networks are also the starting point of Stage B (N2b).

## Data and inputs

- v1 rows, labels, eligibility and split unchanged: train 2022–2024,
  validation 2025 rounds 1–12, test 2025 rounds 13–24 (`manifests/splits.json`).
- The 15 v1 inputs exactly as in `data/processed/v1/`, plus for every driver
  and lap, relative to that driver at cutoff `T = Time(t)`:
  1. `position_gain`: previous position minus current position (S3 definition);
  2. `nearby_rival_pits_2_k`: distinct non-teammates within k positions of
     the driver at their pit entry, entering in the existing two-lap window
     (S3 definition with radius k).
  Reuse the S3 logic (`src/pitstop/s3_data.py`) in a new module; do not edit
  frozen S2/S3/U3/N1 files (their hashes are bound by earlier freezes).
- Two input variants: k = 2 and k = 3 (17 inputs each). Fit the scaling of
  the two new inputs on the train split only; keep the v1 scaling of the 15.
- GRU and TCN windows: W = 15, 18 channels, built as in v1 `windows.py`.
- Repeat the 200 seeded real full-field cutoff checks for the new inputs at
  both k, test the k boundary, teammate exclusion, future/generated pit
  entries and race resets, and check the S3 values are reproduced for
  Verstappen at k = 2.

## Training and selection

- D6 architectures and settings unchanged except input size; seeds 42, 43,
  44; both variants: 18 network fits. Early stopping and thresholds on
  validation (all drivers) with the v1 rules.
- Choose k by the mean validation AP over the 9 runs of each variant (the
  v1 selection metric). Record both variants' results; keep only the chosen
  one for Stage B and the test.
- Report on validation, per network and seed: AP with 95% race bootstrap,
  lap F1, the v1 event metrics, and the same values for Verstappen's rows
  alone, side by side with the v1 networks' saved validation results
  (`reports/validation-v1.json`). Apply D8 first.
- Write `reports/experiment2-n2/N2a.md`, tracked byte copies of the result
  JSON files, and `reports/experiment2-n2/N2a-freeze.json` with config,
  input, scaler, model and threshold hashes of the chosen variant.

## Not in this task

Do not read or score the test split. Stage B fine-tuning is N2b. No
dashboard changes. Start with a short smoke fit and record time and memory;
if impractical locally use the [compute handoff](../COMPUTE.md).

## Allowed changes and acceptance

- Allowed: new modules under `src/pitstop/` for N2 (for example
  `n2_data.py`, `n2a.py`), `tests/test_n2a.py`, `configs/v2/n2a.yaml`,
  `reports/experiment2-n2/` and PROJECT_STATE.md. Use `data/processed/v2/n2/`
  and `runs/v2/n2/` paths; never commit runs or data. Package them outside
  the repository with a `.sha256` file and give the human the release command.
- Run offline pytest (`OMP_NUM_THREADS=1` on macOS), Ruff lint/format, CLI
  help and `git diff --check`. Open one scoped PR, observe CI and update
  PROJECT_STATE.md with real checks, refs, results and the next prompt
  (N2b). Every number must come from files in `runs/` or `reports/`.
- For the report, record in N2a.md in plain words: why the two inputs are
  computed relative to each driver, how k was chosen, and what Stage A
  changes against experiment 1 (only the two inputs).
