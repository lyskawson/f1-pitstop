# N1 versus v1 on Verstappen's test laps (specified before the test)

Committed before the N1 test block was scored. It adds the comparison that
answers the experiment 2 question: do the networks trained for Verstappen
with race-situation inputs (N1) do better than the same networks from
experiment 1 (v1)? It changes no frozen N1 file. The N1 test runs exactly as
frozen in [N1-freeze.json](N1-freeze.json); this comparison reads its saved
output afterwards with `src/pitstop/n1_v1.py`.

## Comparison

- **Pairs.** Each N1 network seed against the v1 run with the same
  architecture and seed: MLP, GRU and TCN, seeds 42, 43 and 44 (9 pairs).
  v1 runs are the frozen ones in [test-v1-freeze.json](../test-v1-freeze.json).
  Their model, config and threshold hashes are checked, and their saved
  test predictions must reproduce the AP in each run's `metrics.json`.
- **Rows.** Verstappen's eligible test keys from the N1 test block. v1 scores
  are joined on (race, driver, lap); labels must agree; keys without a v1
  score are counted and left out of both sides.
- **Thresholds.** Each side keeps its own frozen threshold: N1 from 2024, v1
  from 2025 rounds 1–12. Nothing is re-tuned.
- **Rules.** The U1 rules used by N1, unchanged: primary measure is the
  timely rate (alerts matched at offsets −1 and 0 over labelled changes),
  paired race bootstrap of N1 minus v1 at 97.5% (draws and seed from the U2
  freeze). Outcome: success if the interval lies above 0 and N1 has at most
  0.5 false alarms per race; failure if N1 exceeds that limit or the interval
  lies below 0; otherwise tie; halt if the N1 test D8 check fires.
- **Summary.** Seed means per architecture, descriptive only. Nine
  uncorrected comparisons: one success alone is not evidence.

## What the comparison can and cannot show

Fair: the same races, laps and labels; both sides frozen before this block
was scored for them; the same metric code; neither side used these races
for training, stopping or thresholds.

Not isolated: the two sides differ in more than the race-situation inputs.

| | v1 (experiment 1) | N1 (experiment 2) |
| --- | --- | --- |
| Training rows | all drivers, 2022–2024 | Verstappen only, 2022–2023 |
| Inputs | 15 v1 inputs | the same 15 plus 2 race-situation inputs |
| Stopping and threshold | 2025 rounds 1–12, all drivers | 2024, Verstappen |

So the result compares the two approaches as a whole. A difference cannot be
attributed to the race-situation inputs alone. v1 had more and more recent
training data. With 16 labelled changes in 11 races the intervals will be
wide, and a tie does not show that there is no effect.

Known caveats carried into the report: the team saw the v1 test results on
these races before experiment 2 was designed, and U4 already scored the
logistic models on them, so this is not an untouched estimate. The D8 halt on
2025 rounds 1–12 and its no-leakage audit still need the team's acceptance.
