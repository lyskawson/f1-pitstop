# Draft runbook

## Setup and local checks

Use uv and Python 3.12. Dependency installation needs internet; subsequent tests
use toy data and block internet sockets. No FastF1 data is needed for T1.

```sh
uv sync --locked --extra train
uv run ruff check .
uv run ruff format --check .
uv run --offline pytest
uv run pitstop --help
```

CI uses uv 0.11.7, matching the T1 local version. The train extra uses the PyTorch
CPU index. `grep -ci nvidia uv.lock` must print 0 (grep exits 1 when no matches).
Do not regenerate the lockfile during ordinary setup.

## Data and pipeline order

A human downloads the data once on a local machine, per D12, then shares an
immutable archive plus its SHA-256 manifest through a Release or shared drive.
Agents and tests work offline against that snapshot. Verify hashes before use.
Do not put snapshots, caches, credentials, or runs into Git.

The stage order is below. T2 implements the configured cache-only `download`
and snapshot `verify-data` commands. T3 provides the Python interfaces for
fixed splits, exclusions and labels. T5 implements file-based evaluation.
T4 implements `build-dataset`; T12b implements `export-demo`.

```sh
uv run pitstop download
uv run pitstop verify-data
uv run pitstop build-dataset
uv run pitstop train
uv run pitstop predict
uv run pitstop evaluate --help
uv run pitstop export-demo
```

Only a human acquires data from the network. The T2 `download --from-cache`
command packages existing data offline and needs no login. Training/model
selection and threshold selection
use train/val only. Test evaluation remains locked until explicit human approval
after configurations are frozen. Export the test demo only after that approval.

### FastF1 authentication

Only the human downloading data needs their own F1 TV Access (or higher) account
and logs in locally. See the [FastF1 authentication documentation](https://docs.fastf1.dev/versions/dev/api_reference/accounts_auth.html).
The human runs these commands locally (agents never run authentication):

```sh
uv run python -m fastf1 auth f1tv --authenticate
uv run python -m fastf1 auth f1tv --status
uv run python notebooks/t0_fastf1_spike.py download
```

To remove the local login when it is no longer needed:

```sh
uv run python -m fastf1 auth f1tv --clear
```

The download can be interrupted and rerun; successful requests are cached. It
loads Race sessions only, including race-control messages, weather and Jolpica pit
stops, without telemetry. Weather is cached for later exploration only and is not
used as a feature or added to the raw-laps fixtures. Rerun download to add weather
to races cached before this option was enabled.

Rate limits cause a wait and retry. Other schedule failures are retried up to
three times, with waits of 60 and 120 seconds. Per-race successes and errors are
recorded in `data/t0/download_log.json`. The final log includes `missing_seasons`
and `complete`; any missing season, empty schedule or failed race produces a
clear error and a nonzero exit status. Rerunning retries all requested seasons,
including previously failed schedules, while reusing cached data.

After the human confirms completion, run the cache-only analysis:

```sh
uv run python notebooks/t0_fastf1_spike.py analyze
```

This writes evidence to `data/t0/summary.json` and exports two dry races without
red flags to `tests/fixtures/raw/`. It blocks network connections and returns a
nonzero status for missing sources or incomplete coverage. Review penalty
message context before concluding whether a pit-lane pass changed Stint.

Read [the T0 findings](fastf1-findings.md) before implementing labels or features.
The audit contradicts the assumption that Stint increases identify tyre changes
without exception. It also finds changing planned lap counts and a narrower
post-SC accuracy mask than the decisions describe. Human decisions and a
dedicated contract change are needed before implementing the affected rules.

Tokens stay in the user's FastF1 data
directory. Never commit or paste tokens or credentials, or put them in CI, configs
or agent prompts. Tests and CI never need them.

Keep `data/cache/` after the download so later runs work offline.

## Later tasks

- T0: check FastF1 stint behavior on drive-throughs and total_laps on shortened
  races; audit causal handling of missing observations before feature implementation.
- Implement ingestion/manifest verification, raw self-join labels, fixed split
  manifest, causal features, train-only preprocessing, and aligned windows.
- Add small race fixtures, leakage tests, model implementations and shared training,
  prediction, threshold selection, metrics, and a short offline CI training check.
- Add approved test evaluation, bootstrap comparisons, demo pack, dashboard,
  reports, notebooks, and the full README in their assigned tasks.
- After T1, protect main; use one short branch and one reviewed PR per task.
  Keep all artifacts consistent with [contracts.md](contracts.md) and
  [decisions.md](decisions.md).


## T2: build and share an offline raw snapshot

After the human download has populated `data/cache`, run from the repository root:

```sh
uv run --offline --no-sync pitstop download --config configs/data.yaml --from-cache --snapshot v1
uv run --offline --no-sync pitstop verify-data --manifest data/raw/v1/manifest.json
```

This exports Race sessions for 2022–2025. FastF1 cache-only mode, blocked HTTP
transports and blocked authentication prevent acquisition, including on a cache
miss. Suppressed FastF1 cache-miss logs also become explicit ingestion failures.
No telemetry, weather, labels, imputation, features or model evaluation is run.
A missing schedule or race fails the build; diagnostics in a uniquely named
`data/raw/.v1-*-failure.json` record requested/loaded coverage and errors.
The target `v1/` and archive are not published for an incomplete build.
Existing snapshot directories, archives and publication locks are never replaced.

The builder stages and verifies every payload, creates `data/raw/v1.tar.gz`,
extracts it into a temporary directory and verifies it again before publication.
Its final JSON prints the archive SHA-256. Keep that exact archive and hash for
Alek's GitHub Release; only Alek publishes. Build timestamps and archive metadata
mean a later build under another name need not have identical archive bytes.
Neither snapshots, archives, caches nor credentials belong in Git.

`laps.parquet` retains every source lap row, including generated/inaccurate rows,
pit markers and missing measurements. Literal `"nan"` and `"None"` become genuine
nulls only in Compound/TrackStatus. D3 exclusions are manifest metadata, computed
on exported raw rows: wet/red races, interior gaps exceeding three missing laps,
and race/driver pairs with more than 10% missing Compound or TyreLife. Counts,
first/last lap, interior gaps and per-field missingness describe observed drivers;
they do not prove the completeness of an unobserved driver's source data. No
leading/trailing laps or tyre-change labels are inferred. Special rules flag
Qatar 2023, Monaco 2025 and Qatar 2025 without deleting them.

The manifest records the actual FastF1 version and producing commit, dirty-tree
status, requested seasons/races, loaded races, failures, source URLs, payload sizes
and SHA-256 hashes. Acquisition timestamps are explicitly null when unknown:
parsed cache files and the T0 log do not establish when each source was acquired.
The snapshot build timestamp is separate. D10's approved 3.9 pin takes precedence
over the stale 3.8.x manifest prose in the protected `docs/contracts.md`.

`track_status.parquet` retains the timestamped status stream with Time in session
seconds. `race_control.parquet` retains all message fields with Time as UTC ISO
text. `lap_count_evidence.json` archives all parsed LapCount announcements in
source order, including null updates, source URL, parser and session seconds.
It is optional for archives, validated by the shared `validate_lap_count_evidence`,
and is the input for T4 laps_remaining: see docs/contracts.md for the count known
at T. `events.json.total_laps` is the loader's last non-null
announced value, never an observed lap maximum; it is not approved as an earlier
sample's feature.

`verify-data` reads only the unpacked snapshot. It rejects unsafe paths, symlink
payloads, undeclared/missing/changed files, invalid raw schemas, textual nulls,
invalid event/stream data and coverage/exclusions that disagree with the payloads.
An internally consistent incomplete snapshot reports `complete: false` and exits
2; malformed or corrupted data exits 1. Success exits 0. A fresh extracted copy
can be checked independently of the cache, credentials, Git and FastF1 imports:

```sh
tmp_snapshot=$(mktemp -d)
tar -xzf data/raw/v1.tar.gz -C "$tmp_snapshot"
uv run --offline --no-sync pitstop verify-data --manifest "$tmp_snapshot/v1/manifest.json"
```

The manifest stays inside the snapshot. Prepare a byte-identical copy at
`manifests/data.json` for review, and record human acceptance separately; copying
it does not grant acceptance. Verify the manifest **inside the unpacked version
directory**, not the canonical copy on its own. Payload paths are relative to
that directory. Store the archive hash and local acceptance evidence in the T2
report. Remote PR/CI, independent review and human snapshot acceptance are separate
steps and remain pending until actually performed.

## Fixed splits and D3 exclusions

`manifests/splits.json` records all Race events in the verified snapshot, including
events excluded by D3. Assignments depend only on the season and round. T4 can
select the requested split by race ID before reading its raw laps.

`pitstop.splits.build_split_manifest(events)` reproduces the tracked manifest from
`events.json`. Pass all raw laps for the selected events and the full manifest to
`pitstop.splits.apply_exclusions(laps, events, split_manifest)`. It returns retained
raw rows with `split` and `special_tyre_rule`, plus a derived audit with per-race
coverage and every D3 reason keyed at race or race/driver scope. Run this on raw
rows, including generated rows, to match the verifier's coverage and thresholds.
Store the derived audit under `data/processed/` or in private notes.

## Next-lap labels

Use `pitstop.labels.build_labels(raw_laps)` on the verified split's unfilled raw
laps. It drops generated rows and joins the exact t+1 and t+2 laps by race and
driver. It returns a table of accepted `KEY`/`y` rows and a separate audit of
all real lap keys with observations, nullable labels and reason codes. Join the
accepted table back to D3-retained rows by `KEY` before constructing samples.
Keep the audit's successor observations out of features.

Optional `confirmed_transits` maps exact (race ID, driver number, entry lap)
keys to nonblank source references. Supply verified records only, with an
input hash and a locator that reproduces the confirmation. The v1 audit uses
the default empty mapping. Its archived control messages use UTC and field
lap numbers, while car laps use elapsed session seconds, so the audit lacks
an exact visit-level confirmation from snapshot payloads. The supplementary
training cache probe supports the D2 decision and stays outside the v1
labelling inputs. Continuous visits remain unresolved by default in every split.

For the T3 audit, verify the snapshot, read training events only for the
diagnostics, and record accepted and omitted counts by reason. Keep keyed
audit outputs private. Test evaluation is still gated by D4.

## T4: build the processed dataset

```sh
uv run --offline --no-sync pitstop build-dataset --config configs/data.yaml --snapshot v1
```

The command verifies the raw snapshot, applies the fixed splits and D3
exclusions, builds D2 labels from the unfilled raw laps, then computes the D5
features for every real (non-generated) lap of the retained pairs; field statistics use all drivers of a kept race. It writes
`samples.parquet`, `tabular.npz`, `sequences.npz` and `preprocess.json` to
`paths.processed` (it refuses to overwrite an existing directory). Statistics are fitted on
train sample rows only; `preprocess.json` records the data and split hashes, the
fit row-id hash, payload hashes and the producing commit.

Feature rules chosen where D5 is silent:

- Every aggregate uses only rows with `Time <= T` (laps, lap-count evidence). A rival's
  pit entry counts once its in-lap row has finished, so a truncated stream gives the
  same row.
- Raw `Stint`, `Compound`, `TyreLife`, `Position` and `TrackStatus` are forward-filled
  for at most 3 laps within a driver; anything still missing raises
  `UnresolvedInputError` naming race, driver, lap and feature. No row is dropped.
- `lap_time_rel` and `stint_deg` are masked by `IsAccurate` only. `lap_time_rel` is
  forward-filled without a lap limit; it is 0 until the first accurate lap of the driver (contract rule 1).
  `stint_deg` is 0 until the stint has an accurate lap.
- Window history may use laps that are not sample rows, as long as the lap is real,
  consecutive and at most `t`; a missing lap ends the window and the rest is padding.

## T5: evaluate one run

Use the declared samples table and the accepted data manifest used by the run.
Run this from the evaluation code's Git checkout. A clean checkout makes the
recorded revision reproducible.

```sh
uv run --offline --no-sync pitstop evaluate \
  --predictions "runs/$run_id/predictions.parquet" \
  --samples data/processed/v1/samples.parquet \
  --data-manifest manifests/data.json \
  --output-dir "runs/$run_id"
```

The four paths are required. `--split val` is the default. Supply `--run-id`
when the predictions file holds several runs. The chosen run must predict
every declared sample in the evaluated split exactly once. Other splits may
appear in either input. `--seed` and `--bootstrap-samples` default to 42 and
1000. Pass `--synthetic` only for generated fixtures whose manifest includes
`"synthetic": true`.

Evaluation freezes `threshold.json` on validation and records the result in
`metrics.json`. Both record the SHA-256 of inputs and the producing revision.
An exact retry preserves both files. A subsequent split can add records to
`metrics.json` while preserving the validation metrics and the threshold bytes.
Use the same declared sample file, manifest and bootstrap settings for both
splits. Conflicting retries fail. Empty validation cannot establish a threshold.
With all-negative validation, thresholds that produce alarms have F1 of zero
and the largest observed score wins. A group with neither a positive nor an
alarm has undefined F1. A group with either one and zero matches has F1 of zero.
Precision requires alarms, and recall and AP require positives.

Status groups use the flags on each sample at lap t. Event matching stays
within each group, race and driver and uses actual lap numbers. Bootstrap
resamples separate copies of complete races from each group. Metric intervals
use the defined replicates and record the number omitted. Metric and interval
names such as `events.1.recall` identify entries in the nested event records.

Test evaluation requires prior explicit human approval after the configs are
frozen. Use `--split test --test-approval "<approval reference>"` with the
test predictions and the existing validation run directory only after obtaining
approval. The command records the reference and requires the frozen threshold.
If a project's evaluated AP or lap F1 exceeds 0.6 in any group, the artifact
records a pending leakage audit and the command exits 2. Review that audit
before reporting results. Exit 0 indicates completion and exit 1 indicates
an input or publication error for a configured evaluation.

Training can use `pitstop.metrics.select_threshold(y, scores)` on validation
scores. For tabular evaluation, `pitstop.evaluate.align_predictions` validates
and aligns predictions to samples, and `pitstop.metrics.group_metrics` evaluates
the resulting rows at a supplied threshold. `pitstop.metrics.paired_bootstrap`
accepts aligned predictions from two runs for the same keys, labels and split,
and their respective frozen thresholds. It reports left-minus-right intervals
and marks an interval containing zero as a tie.

## T6: train the baselines

```sh
uv run --offline --no-sync pitstop train --config configs/constant.yaml
uv run --offline --no-sync pitstop train --config configs/logreg.yaml
uv run --offline --no-sync pitstop train --config configs/lightgbm.yaml
```

Each command fits on `split == "train"` rows only (LightGBM stops early on val AP
and saves the best iteration), writes `runs/<run_id>/` with the artifacts listed
in the contract, and then writes `predictions.parquet` for train and val rows.
The test split is never read for prediction. `pitstop predict --run-dir runs/<run_id>`
reloads the saved model and rewrites the predictions. Then run T5 evaluation on
the validation split for each run (see above).

LightGBM needs the system OpenMP library (`libgomp1` on Debian). If importing
it fails with `libgomp.so.1: cannot open shared object file`, install it.

## T8: MLP and the shared neural loop

```sh
uv run --offline --no-sync pitstop train --config configs/mlp.yaml
```

`train.fit_torch` is the loop for every neural model: AdamW, BCE with logits,
seeded per-epoch shuffling, early stopping on val AP, best-epoch weights. It
writes `model.pt` (CPU `state_dict`) and `history.json` (one entry per epoch plus
`{"best_epoch": n}`). `predict` rebuilds the model from `config.yaml` via
`predict.MODELS`. T10 adds its model class there. Config `input`
(`tabular` or `sequences`) selects the array. Then evaluate on val as above.

`fit_torch` calls `torch.use_deterministic_algorithms(True)` for the whole process; T9 and T10 models must use deterministic CPU ops.

## T9: GRU

```sh
uv run --offline --no-sync pitstop train --config configs/gru.yaml
```

`models/rnn.py` is a two-layer GRU (`cell: lstm` swaps in an LSTM) on the
15-lap windows from `sequences.npz`. The logit comes from the last time step,
which is always a real lap. `bidirectional: true` raises. It trains through
`fit_torch` like the MLP, with gradient clipping at 1.0. Evaluate on val as above.

## T10: TCN

```sh
uv run --offline --no-sync pitstop train --config configs/tcn.yaml
```

`models/tcn.py` is a causal TCN on the 15-lap windows: three residual blocks of
two convolutions (32 channels, kernel 3, dilations 1, 2, 4), padded on the left
only. The logit comes from the last time step. `causal: false` raises. It trains
through `fit_torch` like the GRU. Evaluate on val as above.

## T11: validation experiments

```sh
uv run --offline --no-sync python -m pitstop.experiments tune     # D6 grid, writes configs/final/
uv run --offline --no-sync python -m pitstop.experiments final    # 6 models x seeds 42, 43, 44
uv run --offline --no-sync python -m pitstop.experiments summary  # reports/validation-v1.{json,md}
```

Val split only. `--workers 3 --threads 4` are the defaults (parallel processes,
torch threads each). Run from one clean commit: `summary` refuses runs from several
revisions or a dirty tree. A val AP or F1 above 0.6 raises the D8 leak alarm and stops.

## T7: Streamlit race view

```sh
PITSTOP_DEMO_DIR=demo uv run --group app streamlit run app/streamlit_app.py
```

The app reads precomputed packs from `demo/`, or from the directory in
`PITSTOP_DEMO_DIR`. Since D1 these are `demo/exp1/` and `demo/exp2/` (see
"D1: dashboard" below); the T7–T13 sections describe earlier versions. Without
a pack a tab shows an info message; tests use synthetic packs.

## T12b: demo pack

```sh
uv run --offline --no-sync pitstop export-demo --output-dir demo   # needs runs/, data/processed/v1, data/raw/v1
```

Run it from a clean committed revision (a bare `export-demo` stays a stub, like the other stages, so pass `--output-dir`). It only reads saved files (no training,
prediction or evaluation) and writes `demo/{predictions,samples}.parquet`,
`metrics.json`, `thresholds.json` and `metadata.json`. Rule `seed42_one_run_per_model`
v1: the seed-42 run of each of the six models listed in `reports/test-v1.json`; a run
without test metrics and a recorded `test_approval` is refused. Races: the first three
test races of `samples.parquet` in ascending `race_id`. Metrics and thresholds are
copied unchanged. A second export gives byte-identical files; `metadata.json` records
the last commit that changed code (`src`, `pyproject.toml`, `uv.lock`), so committing
`demo/` does not change it.

## T12: locked test evaluation

Only with explicit human approval, once, from one clean commit, after `reports/test-v1-freeze.json`
is committed. Nothing is retrained or re-thresholded.

```sh
for run in $(uv run --offline --no-sync python -c "import json; print(*json.load(open('runs/final.json')))"); do
  uv run --offline --no-sync pitstop predict --run-dir "runs/$run" --test-approval "<approval>"
done
uv run --offline --no-sync python -m pitstop.experiments test --test-approval "<approval>"
```

`predict` adds test rows only with `--test-approval`. Run it once per run and never
repeat it: a rewrite of `predictions.parquet` no longer matches the test
`predictions_sha256` recorded in `metrics.json`. The `test` step runs
`evaluate --split test` for the 18 runs (frozen val thresholds), stops on the D8 leak
alarm, and writes `reports/test-v1.{json,md}`. Running the `test` step again only
rebuilds the summary from the saved metrics.

## Frozen runs (runs-v1)

The 36 T11 run directories, including the single T12 test evaluation of the 18
final runs, are published as the
[runs-v1 release](https://github.com/lyskawson/f1-pitstop/releases/tag/runs-v1).
From the repository root:

```sh
gh release download runs-v1 --repo lyskawson/f1-pitstop --pattern 'runs-v1.tar.gz*'
sha256sum -c runs-v1.tar.gz.sha256 && tar -xzf runs-v1.tar.gz
```

Archive SHA-256: `122b60c80561a9f32d361b2431c44b854ba16691b44d41e2acbb954bc94986f6`.
Extraction creates `runs/<run_id>/`, `runs/tuning.json` and `runs/final.json`.
The runs are read-only evidence: do not retrain them, and never repeat the test
evaluation. `runs/` stays out of Git.

## T13a: dashboard views

The app now has three tabs on the demo pack: Race view (unchanged), Field heatmap
(drivers x target lap, score colour, red outline = real tyre change, black dot =
score >= frozen threshold) and Model comparison (table and AP chart from the "test"
/ "overall" group of `metrics.json`; nothing is recomputed). Race and model
selectors are shared above the tabs. A missing or inconsistent `metrics.json` only
affects the comparison tab; `metadata.json` supplies event names (race_id fallback).

## T13b: experiment 2 view and the v2 pack

`demo/v2/` is a small committed pack (about 56 KB) copied from the single approved
U4 test run on 2025 rounds 13–24. Export it from a clean committed revision after
restoring `runs/v2/u3/test/` from release `runs-v2-s2s3` (asset
`runs-v2-u3.tar.gz`, checked against its `.sha256` file):

```sh
uv run --offline --no-sync python -m pitstop.demo_v2 --archive /path/to/runs-v2-u3.tar.gz
```

The exporter reads files only. It checks that `runs/v2/u3/test/result.json` is
byte-identical to `reports/single-driver-v2/U4-test.json`, that U4 ran under
`U2-freeze.json`, and (with `--archive`) that the local run files equal the
release members. It writes:

- `predictions.parquet`: the four models' saved scores with key, `y`, `sc`,
  `vsc`, `special_tyre_rule`, `score` and `target_lap`, plus `model`.
- `episodes.parquet`: one row per alert episode and per labelled stop, copied
  from the per-race `alert_timing` of `U4-test.json`. `forecast_lap` is the
  target lap of the alert, `alert_lap` = `forecast_lap` - 1, `offset` =
  forecast - stop. Class: -1 and 0 timely, +1 late, -2 early, unmatched alert
  false_alarm, unmatched stop missed. U4 also counts offset -1 as early; the
  totals check compares against U4's own counts, so both views agree. The
  export fails unless alerts, stops, detected, missed, timely, early, late and
  false alarms per model equal `U4-test.json` exactly.
- `metrics.json`: values copied from `U4-test.json` (timely rate, false alarms
  per race, both comparisons with outcome and 97.5% interval, AP/F1 with 95%
  intervals, per-race counts, eligibility).
- `thresholds.json` (from `U2-freeze.json`) and `metadata.json` (event names,
  source SHA-256 values, release asset hash, export commit, payload hashes).

A second export is byte-identical. The app's fourth tab, "Verstappen (exp. 2)",
reads `demo/v2/` (below `PITSTOP_DEMO_DIR`) and computes no metric. A missing or
inconsistent v2 pack shows a message in that tab only.

## Experiment 2 networks view and the N1 pack

`demo/n1/` is a small committed pack (about 100 KB) copied from the single
approved N1 test run on 2025 rounds 13–24: the nine networks (MLP, GRU, TCN ×
seeds 42–44). Export it from a clean committed revision after restoring
`runs/v2/n1/test/` from release `runs-v2-n1-test`:

```sh
uv run --offline --no-sync python -m pitstop.demo_n1
```

It uses the `demo/v2` layout and checks: `runs/v2/n1/test/result.json` equals
`reports/single-driver-v2/N1-test.json`, the run was made under
`N1-freeze.json`, the predictions match the test eligibility, the episode
totals equal the N1 alert timing exactly and the thresholds equal the freeze.
`metrics.json` carries no comparisons; the network-versus-baseline and
N1-versus-v1 comparisons are in `reports/single-driver-v2/N1.md`.

The "Verstappen (exp. 2)" tab now shows the networks: pick a race, a network
and a seed to see the score per lap, the frozen threshold, real tyre changes,
SC/VSC laps and each alarm's class, then the per-race counts and a table over
all test races. The earlier logistic-only U4 view stays below it in a
collapsed section, reading `demo/v2/`.

## D1: dashboard

Run it locally from the repository root (`uv sync --locked --extra train --group app` once):

```sh
uv run --group app streamlit run app/streamlit_app.py
```

The app has five Polish tabs and no controls above them:

1. **Start** — what is predicted, the two experiments, one legend for every
   chart and the Verstappen seed-mean table (experiment 1 vs Stage A and
   Stage B), copied from `reports/experiment2-n2/N2.md`.
2. **Eksperyment 1 — cała stawka (baseline)** — race, driver, model and seed
   (default 42). The chart's top panel shows the score at the target lap, the
   frozen threshold, real changes, SC/VSC laps and alarm diamonds (on time,
   late, early, false alarm); the bottom panel shows the unscaled tyre age and
   `stint_deg` of that driver at lap t. Then the field heatmap and the test
   table of all 18 v1 runs.
3. **Eksperyment 2 — Verstappen** — race, stage (A or B), network and seed
   (default 42): the same chart, the counts for that race and a table over
   the 11 test races per network and seed for both stages.
4. **Porównanie z artykułem** (D2) — why the paper of Sasikumar et al. (2025)
   reaches F1 0.81 while our networks reach about 0.19: a short summary, the
   R0–R4 results table and the step table copied from
   `reports/paper-replication/R1-test.json` (equal to R1.md), a bar chart of
   seed-mean F1 and AUC-PR, and a race view (race, driver, arm R0–R3L, seed,
   default 42). Its top panel draws the score on the lap it refers to (R0 at
   lap t+1, the paper arms at lap t, the in-lap), the frozen threshold, red
   in-lap lines, SC/VSC bands and alarm diamonds (green on an in-lap, black
   otherwise); the bottom panel shows position and raw lap time in seconds.
   R4 is not in the race view: its test rows are random windows of 74 races.
5. **Odtworzenie wyścigu** (T13c) — race, stage, network and seed (default
   42), the same choices as tab 3. One self-contained player (`st.iframe`
   with `app/replay_player.html`, the race embedded as JSON, plain
   JavaScript on SVG, no network request): play/pause, speed 1×/5×/20×/60×,
   a scrubber over race time with SC/VSC bands, race time and lap. Every car
   is a dot in its team colour with a three-letter label (Verstappen ringed
   in black) on the real circuit outline of that race (T13d) and a running
   order beside it. Position model: race distance is completed laps plus the
   fraction of the current lap, linear between the previous and the current
   lap end (lap 1 starts at the race start); a car at fraction f of its lap
   is drawn at arc length f × outline length from the start/finish line, so
   it moves at a constant speed along the lap and its spot can differ from
   reality in corners, while order and gaps follow the lap times (the
   caption says so); a car between pit-lane entry and exit sits on a
   schematic pit-lane segment beside the start/finish straight; it
   disappears after its last recorded lap; lapped cars trail. Not real
   telemetry. Beside the track, Verstappen's
   experiment 2 score for lap t+1 appears when his lap t ends, with the
   frozen threshold, an alarm badge when the score is at or above it, the
   real change at his pit entry, SC/VSC laps of the winner (`TrackStatus` 4
   = SC, 6/7 = VSC; equal to the `sc`/`vsc` of `demo/exp2/` on all 660 of
   his laps), alarm diamonds when announced and their class only after the
   matched change (false alarms after the race end, missed changes after
   the change lap). Playback runs in the browser; only the four controls
   rerun Streamlit. Scores, thresholds and episodes come from `demo/exp2/`.

Each tab loads its own pack; a missing pack shows an info message and a pack
whose payload hash differs from `metadata.json` shows an error, in that tab
only (the replay tab needs both `demo/replay/` and `demo/exp2/`). The app
computes no metric.

### Packs

Export both packs from a clean committed revision, after restoring
`runs/` (release `runs-v1`), `runs/v2/n2/test/` (release `runs-v2-n2-test`)
and `data/processed/v1`, `data/raw/v1`:

```sh
uv run --offline --no-sync python -m pitstop.dashboard_packs both
```

`pitstop.dashboard_packs` only reads saved files. Each pack holds
`rows.parquet` (one row per test lap: key, target lap, `y`, SC/VSC, special
tyre rule, unscaled `tyre_age` and `stint_deg`, one float32 score column per
model), `episodes.parquet` (one row per alert episode or missed stop from
`s2_metrics.alert_timing` on the saved scores and frozen thresholds),
`metrics.json` and `metadata.json` (source and payload SHA-256, export
commit). Tyre age and `stint_deg` are the v1 inputs with the train-fitted
scaling of `preprocess.json` inverted (tyre age rounded to whole laps,
`stint_deg` to 4 decimals). A second export is byte-identical.

- `demo/exp1/` (1,102,185 bytes): the 18 frozen v1 runs on all 11 test races,
  all drivers (12,354 laps, 301 changes). The export checks the run files
  against `reports/test-v1-freeze.json` (except `metrics.json`, which gained
  the test split after the freeze), that the saved scores reproduce the test
  AP, precision and recall of each run, that these equal
  `reports/test-v1.json`, and that the episode totals of the nine networks
  equal the v1 totals in `N2-test.json` exactly. The baselines have no
  reported episode totals; `metrics.json` marks them with
  `timing_checked_against: null`.
- `demo/exp2/` (158,557 bytes): the nine Stage A and nine Stage B networks of
  the single N2 test run on Verstappen's 660 test laps (16 changes). The
  export checks that `runs/v2/n2/test/result.json` equals `N2-test.json`, the
  thresholds equal both freezes, the episode totals and false alarms per race
  equal `N2-test.json` exactly, and the start-page table equals the N2.md
  seed-mean rows.

### Paper-comparison pack (D2)

Export from a clean committed revision after restoring `runs/r1/` (release
`runs-r1`), the v1 runs (`runs-v1`), `data/processed/v1` and `data/raw/v1`:

```sh
uv run --offline --no-sync python -m pitstop.dashboard_r1
```

`pitstop.dashboard_r1` only reads saved files and writes `demo/r1/`
(1,294,855 bytes): `rows.parquet` (one row per R0 test lap: key, `y_next`
(our next-lap label), `y_paper` (in-lap label, empty for the 216 rows without
lap t−1), SC/VSC, special tyre rule, unscaled `position`, raw `lap_time_s`
from `data/raw/v1/laps.parquet`, one float32 score column per arm and seed for
R0–R3L), `metrics.json` (frozen thresholds, R0–R4 seed means and per-seed
values, the step table) and `metadata.json` (source and payload SHA-256,
export commit). The export checks that `runs/r1/test/result.json` equals
`R1-test.json` and names the R1 freeze; the R1–R3L thresholds and their
`threshold.json` files equal `R1-freeze.json` and the R0 thresholds come from
the v1 GRU runs checked against `test-v1-freeze.json`; every arm and seed has
the rows, positives and races of `R1-test.json` and its saved scores
reproduce the reported precision and recall at the frozen threshold; every
paper in-lap is an R0 next-lap change; the results and step tables equal the
R1.md lines. A second export is byte-identical. If the report submodule
pointer is moved locally, run the export with
`GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=submodule.f1-pitstop-report.ignore
GIT_CONFIG_VALUE_0=all` so the clean-tree check ignores it.

### Replay pack (T13c)

Export from a clean committed revision with `data/raw/v1` restored:

```sh
uv run --offline --no-sync python -m pitstop.dashboard_replay
```

`pitstop.dashboard_replay` reads `data/raw/v1/laps.parquet` (refused unless
its SHA-256 equals `data/raw/v1/manifest.json`) with a filter on the 11
races of `demo/exp2/metadata.json` (any other race is refused),
`manifests/driver-team-v1.csv` and the circuit outlines in
`assets/circuits/`, and writes `demo/replay/` (`laps.parquet` 255,105
bytes, `circuits.json` 203,869 bytes, `metadata.json` 12,260 bytes; the
export refuses a payload over 3 MB). One row per driver and real lap: key, `driver_id`, `team_id`, label,
lap end `time_s`, `lap_time_s`, `lap_start_s` (previous lap end, race start
on lap 1), position, `pit_in_s`, `pit_out_s`, the pit-lane stay
`pit_lane_from_s`/`pit_lane_to_s` (on the entry lap; a pit-lane start opens
at the race start, a car retiring in the pit lane stays there until its last
lap end), compound and track status; seconds of session time.
`metadata.json` holds each race start (earliest lap-1 `Time − LapTime`),
the 60 laps whose missing `LapTime` was filled with lap end minus lap start,
the 9 FastF1-generated laps that were dropped (a car disappears after its
last real lap), the label rule (family name without `jr`/`sr`, three
upper-case letters; a clash within a race would append the driver number;
there is none), source and payload SHA-256 and the export commit. A second
export is byte-identical.

Circuit outlines (T13d): `assets/circuits/` holds the 11 GeoJSON outlines of
[bacinger/f1-circuits](https://github.com/bacinger/f1-circuits) at `fda4a2f`
(MIT, `LICENSE.md`), the race → circuit map and their SHA-256 in
`manifest.json` (the export refuses a changed file), and
`start_finish.json`: per circuit the index of the outline point at the
start/finish line and the driving direction (`as_listed` or `reversed`;
only Singapore is reversed), each with its basis. These entries were placed
offline from the known layout of each circuit, not from a map, so
`confirmed_against` stays null until a human checks them with the images in
`app/screenshots/circuits/`. `circuits.json` holds, per race, the outline
projected equirectangularly at its mean latitude, started at the
start/finish point and turned to the driving direction, rotated so its long
axis is horizontal (a rotation, never a mirror), fitted into the player's
800×400 SVG box and resampled to 400 points evenly spaced by arc length,
plus a schematic pit-lane segment beside the start/finish line (0.04 lap
before to 0.01 lap after it, 18 units off the track, away from the centre).
Regenerate the check images with
`uv run --offline --no-sync python -m pitstop.dashboard_replay --previews <dir>`
(one SVG per circuit; the PNGs in `app/screenshots/circuits/` are their
headless-Chromium renders).

The earlier packs (`demo/*.parquet` of T12b, `demo/v2/` of T13b, `demo/n1/`
of the N1 view) were removed from `demo/` in D1; the app no longer reads
them. Their numbers stay in `reports/test-v1.md`,
`reports/single-driver-v2/U4-test.json` and `N1-test.json`; the old
exporters (`pitstop export-demo`, `pitstop.demo_v2`, `pitstop.demo_n1`) can
rebuild them from the releases, and Git history keeps the committed copies
(last at `0ff3972`).
