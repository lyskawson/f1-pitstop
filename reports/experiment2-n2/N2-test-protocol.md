Status: written and committed before any 2025 rounds 13–24 row was read for N2

# N2 · Test protocol (Stage A and Stage B against experiment 1)

One scoring of the frozen Stage A ([N2a-freeze.json](N2a-freeze.json)) and Stage B
([N2b-freeze.json](N2b-freeze.json)) networks on 2025 rounds 13–24, after an
explicit human approval. Design: [D13](../../docs/decisions.md#d13--experiment-2-design-n2).
Code: `src/pitstop/n2b.py` (`test`), bound by the N2b freeze.

## Rows, inputs and models

- Rows: the v1 test rows of `data/processed/v1` (v1 labels, eligibility and
  exclusions), all drivers. Verstappen's rows are those whose race and car
  number belong to `max-verstappen` in the roster.
- Inputs: the 15 v1 inputs exactly as in v1, plus `position_gain` and
  `nearby_rival_pits_2_k3`, computed by `n2_data.race_situation` from the full
  field of the test races and scaled with the frozen Stage A scaler. GRU and
  TCN read the v1 windows with the two channels inserted before `is_pad`. The
  same input arrays serve Stage A and Stage B.
- Models and thresholds, each side with its own frozen threshold, never
  re-chosen after the freeze:
  - **v1:** the nine frozen v1 network runs of `reports/test-v1-freeze.json`
    (MLP, GRU, TCN, seeds 42–44) with their `threshold.json`. Their saved test
    predictions are used, after `n1_v1.v1_runs` checks the file hashes and that
    the predictions reproduce the reported v1 test AP.
  - **Stage A:** the nine N2a k = 3 networks with their all-driver validation
    thresholds, on all drivers and on Verstappen's rows. On Verstappen's 2025
    rounds 1–12 rows these thresholds gave 0.25–0.62 U1 false alarms (unmatched
    alert episodes) per race (`stage_a_timing` in N2b-selection.json), close to
    the 0.5 limit, so a Stage A U1 failure on that limit is possible; the
    threshold is still not changed.
  - **Stage B:** the nine fine-tuned networks with their pooled out-of-fold
    thresholds, on Verstappen's rows.
- Pairs are always the same architecture and seed (e.g. `tcn_s43` against
  `tcn_s43`).

## Comparisons

1. **Verstappen's test keys, U1 rules unchanged** (rules, draws and seed from
   [U2-freeze.json](../single-driver-v2/U2-freeze.json)): per network and seed,
   27 comparisons. The candidate is the left side.
   - Stage B minus v1
   - Stage A minus v1
   - Stage B minus Stage A

   Primary measure: timely rate (timely matches at offset −1 or 0 in the S2
   one-to-one episode matching, divided by labelled changes, pooled over the
   races of a draw) at each side's frozen threshold. Paired race bootstrap,
   1,000 draws, seed 42, 97.5% percentile interval; a draw without changes is
   omitted and counted.

   | Outcome | Rule |
   | --- | --- |
   | Success | Lower bound strictly above 0, candidate at most 0.5 false alarms per race, no D8 alarm |
   | Tie | Interval contains 0 (an exact 0 bound included), candidate within the limit |
   | Failure | Upper bound below 0, or the candidate above 0.5 false alarms per race |
   | Halt | A D8 alarm (below) stops reporting until a leak audit |

2. **All drivers' test rows, v1 rules:** per network and seed, Stage A minus
   v1, paired race bootstrap of AP (B = 1000, seed 42, 95%). A difference whose
   interval contains 0 is a tie (D8).

The 27 Verstappen comparisons keep U1's 97.5% level and are **not
family-wise corrected**; one success must not be read as evidence that a
network is better. Outcomes are reported per seed and summarized as
"k of 3 seeds" per network.

## Secondary, descriptive

For every scored side (v1, Stage A, Stage B; Verstappen, and all drivers for
v1 and Stage A): AP with a 95% race-bootstrap interval, lap F1, event k = 1
and k = 2 metrics, detected, timely, early, late, missed stops and false
alarms per race, the green, SC/VSC and special-rule groups, paired 95% AP and
F1 differences for each Verstappen comparison, and seed means (descriptive
only).

## D8 leak alarm

Before any result is reported: any AP or lap F1 above 0.6 in the overall,
green, SC/VSC or special-rule group of a Stage A or Stage B frame (all drivers
or Verstappen) sets every Verstappen outcome to halt and starts a leak audit.
v1 values were already reported in experiment 1 and are not re-audited.

## Order and gates

1. N2b fold selection, final models, this protocol and `N2b-freeze.json` are
   committed. `n2a freeze-check` and `n2b freeze-check` pass.
2. **Stop.** A human approves one scoring in writing. The approval is recorded
   in `reports/experiment2-n2/N2-approval.json` with `block: test`, a human
   reference and the SHA-256 of both freeze files, tracked and committed.
3. `uv run python -m pitstop.n2b test --approval reports/experiment2-n2/N2-approval.json`
   checks the approval and both freezes, creates the single-use marker
   `runs/v2/n2/test.started.json`, and only then reads the test laps and the
   v1 test predictions. A second run is refused.
4. Results go to `runs/v2/n2/test/result.json` and, as a byte copy with the
   report, to `reports/experiment2-n2/N2.md`.

The test scoring path ran once on 2025 rounds 1–12 in a temporary folder
(`dry-run`), with no approval, no marker and no v1 test file, to check the
mechanics. Those values carry no meaning because Stage B trained on those
rows.

## Contamination

The team has seen the v1, U4 and N1 results on 2025 rounds 13–24, and k, the
Stage A stopping points and thresholds, and the Stage B epoch counts and
thresholds were chosen on 2022 to 2025 rounds 1–12 only. A test result is
therefore not an untouched estimate.
