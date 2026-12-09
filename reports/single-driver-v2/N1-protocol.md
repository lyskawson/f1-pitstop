Status: FROZEN before any 2025 score

# N1 · Protocol for the experiment 2 networks

N1 repairs experiment 2. The main Verstappen models are the three v1 network
architectures, MLP, GRU and TCN. Logistic regression, LightGBM and the
train-prevalence constant are baselines only. The agreed
[U1 rules](U1-protocol.md) apply unchanged. Only the model list changes.
Experiment 1 and all S2, S3 and U1–U4 artifacts are unchanged.
[Task brief](../../docs/handoff/prompts/N1-verstappen-networks.md) ·
[Configuration](../../configs/v2/n1.yaml) · [Code](../../src/pitstop/n1.py)

## Data, target and blocks

- Target, cohort and eligibility are those of S2: a D2 tyre change on
  lap t+1 for Max Verstappen at Red Bull, predicted at `T = Time(t)` under
  the D2 and D3 rules.
- Fit on 2022–2023 (1,873 rows, 60 changes). Choose stopping and thresholds
  on 2024 (19 races, 1,046 rows, 28 changes).
- Historical descriptive block: 2025 rounds 1–12 (8 eligible races, 482
  rows, 15 changes). Locked test: 2025 rounds 13–24.
- No new inputs. Every model reads the frozen `traffic17` bundle: the 15 v1
  inputs plus `position_gain` and `nearby_rival_pits_2`. Both are built from
  the full field by the existing S3 code.
- The fit and 2024 rows are the frozen S3 bundle produced under
  `configs/v2/s3-u2.yaml`. Its scaler equals the one in
  [U2-freeze.json](U2-freeze.json).
- The 2025 rows are rebuilt with the U3 runner path (`build_block` and
  `matrices`) and the same frozen scalers. They must equal the frozen S2
  `focal15` rows exactly, and they pass the 200-row cutoff audit.
- **Windows.** GRU and TCN read W = 15 laps, t−14..t, built from the scaled
  `traffic17` rows of the same race and driver. Padding is zeros on the
  left, plus an `is_pad` channel, giving 18 channels.
  - As in v1 `windows.py`, a window stops at the first missing row.
  - The code checks three properties: the last step equals the tabular row,
    every real step is lap t−k of the same race and driver, and no step lies
    after t.
  - One difference from v1: the context holds only labelled N1 rows, not
    every real lap, so a D2-omitted lap also ends the history.

## Models

The settings are the v1 D6 configs, unchanged except `input_size` (17 for
the MLP, 18 for GRU and TCN). Training rows are Verstappen's only.

| Role | Model | Config | Fits |
| --- | --- | --- | --- |
| Main | MLP | `configs/mlp.yaml` | seeds 42, 43, 44 |
| Main | GRU | `configs/gru.yaml` | seeds 42, 43, 44 |
| Main | TCN | `configs/tcn.yaml` | seeds 42, 43, 44 |
| Baseline | Logistic regression | `configs/logreg.yaml` | once (seed 42) |
| Baseline | LightGBM | `configs/lightgbm.yaml` | once (seed 42) |
| Baseline | Constant (train prevalence) | `configs/constant.yaml` | once |

- Every model's stopping epoch is chosen by 2024 AP. LightGBM's iteration
  is chosen by 2024 early stopping on AP.
- Thresholds: maximum 2024 lap F1, with ties going to the larger threshold.
- Each network seed is its own frozen model, with its own epoch and
  threshold. No seed is chosen by its score, and no scores are averaged
  into an ensemble.

## Measures and outcome rules (U1, unchanged)

- **Primary:** the timely rate, i.e. timely matches (offset −1 or 0 in the
  S2 one-to-one episode matching) divided by labelled changes, pooled over
  the races of a draw, at each model's frozen threshold.
- **False-alarm limit:** at most 0.5 unmatched alerts per eligible race for
  the candidate, which here is the network seed on the left of a comparison.
- **Comparisons:** each network seed minus logistic regression, and each
  network seed minus LightGBM: 3 × 3 × 2 = 18 comparisons. The constant is a
  descriptive floor.
- **Intervals:** 97.5% paired race-bootstrap percentile intervals, 1,000
  draws, seed 42. A draw with zero labelled changes is omitted and counted.
- **Outcomes:**

  | Outcome | Rule |
  | --- | --- |
  | Success | Lower bound strictly above 0, false alarms within the limit, no D8 alarm |
  | Tie | The interval contains 0 (an exact 0 bound included), false alarms within the limit |
  | Failure | Upper bound below 0, or the candidate is over the false-alarm limit |
  | Halt | Any AP or lap F1 above 0.6 starts the D8 leakage audit before any report |

- **Seeds:** the outcome is reported per seed and summarized per network as
  "k of 3 seeds". Seed means of AP, lap F1, timely rate and episode counts
  are descriptive only.
- **Multiplicity:** U1 corrected two comparisons with Bonferroni, which
  gives 97.5%. N1 keeps the 97.5% level as the brief requires. With 18
  comparisons this is **not family-wise corrected**: a single success must
  not be read as evidence that a network is better.
- **Secondary, descriptive, 95% intervals:**
  - AP and lap F1 with race-bootstrap intervals;
  - k = 1 and k = 2 event metrics;
  - detected, timely, early (−2), late (+1) and missed stops;
  - false alarms per race;
  - signed and absolute lap error;
  - paired AP and F1 differences against both baselines;
  - green and SC/VSC groups, and the special-rule group.

## Order and gates

1. Commit the code, prepare and verify the inputs, run the smoke fit and
   then all fits, before writing this protocol.
2. Run the D8 check on 2024. Commit this protocol.
3. Write and commit [N1-freeze.json](N1-freeze.json). It holds the hashes of
   the configs, inputs, scaler, model files, thresholds and this protocol.
4. Score the frozen models once on 2025 rounds 1–12, as descriptive
   evidence. The D8 check comes first.
5. **Stop.** 2025 rounds 13–24 are scored once only with explicit human
   approval. The approval is recorded in `N1-approval.json`, bound to the
   freeze hash, and the U3 one-shot marker goes under `runs/v2/n1/`.

**Contamination.** 2025 rounds 13–24 were already scored once for the U4
logistic models, and the team saw the v1 test results on these races. An N1
test result is therefore not an untouched estimate. The 2024 block chose
every stopping point and threshold. 2025 rounds 1–12 were v1 validation and
the S2 historical block.
