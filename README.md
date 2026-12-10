# F1 pit stop prediction

At the end of every lap, this project predicts the probability that a driver
changes tyres on the **next** lap. It uses only information known at that
moment: tyres, stint, pace, position, gaps, safety car and the rest of the
field. The data are FastF1 race sessions from 2022 to 2025. Only dry races
are used: races with intermediate or wet tyres or a red flag are excluded
([D3](docs/decisions.md#d3--data-scope)).

Experiment 1 trains on 2022–2024 and tunes on 2025 rounds 1–12. Every
experiment is tested once on 2025 rounds 13–24. Round 13 (the wet Belgian GP)
is excluded, so the test has 11 races.

## Results in brief

**Experiment 1: all drivers, six models**
([test-v1.md](reports/test-v1.md)). Six models were tested once: a
constant, logistic regression, LightGBM, MLP, GRU and TCN, each with three
seeds. The test has 11 races, 12,354 laps and 301 tyre changes.

- Seed-mean average precision (AP): MLP 0.115, GRU 0.113, LightGBM 0.109,
  TCN 0.105, logistic regression 0.095 and the constant 0.024.
- Lap F1 is 0.189 for the GRU and the MLP and 0.187 for the TCN.
- In paired race-bootstrap comparisons with LightGBM, only the constant
  differs at every seed. The 11 races give wide confidence intervals, so no
  ranking among the models is claimed.

**Experiment 2: networks for Max Verstappen**
([N2.md](reports/experiment2-n2/N2.md)). The same MLP, GRU and TCN were
improved in two stages:

- **Stage A** added two race-situation inputs.
- **Stage B** fine-tuned Stage A on Verstappen's laps, chosen by
  leave-one-season-out cross-validation.

The test covers his 660 laps with 16 tyre changes.

- Across the field, Stage A did not change ranking quality: 7 of 9 AP
  comparisons with experiment 1 are ties.
- For Verstappen, all 27 planned comparisons fail the false-alarm limit of
  0.5 per race. Stage A gives 1.00–1.82 false alarms per race and Stage B
  0.91–2.09.
- The seed-mean timely-detection rates are 0.00–0.15 for both stages and
  experiment 1.
- Experiment 2 does not show that either idea improves the networks.

**Comparison with Sasikumar et al. (2025)**
([R1.md](reports/paper-replication/R1.md)). The paper reports F1 0.81 and
AUC-PR 0.88 for a Bi-LSTM. We added its protocol to our split one element at
a time:

- Asking the paper's question ("is lap *t* the in-lap?") with the same GRU
  raises F1 from 0.189 to 0.656.
- Adding the raw lap time, which includes the drive into the pit lane,
  raises F1 to 0.902.
- The gap comes from the question asked, not from weaker networks.

## Dashboard

![Race replay with Verstappen's experiment 2 predictions](app/screenshots/replay-stop.png)

![Experiment 2 tab](app/screenshots/experiment2.png)

The Streamlit app in Polish has five tabs:

1. **Start**: what is predicted, the chart legend and Verstappen's
   experiment 1 vs experiment 2 table.
2. **Eksperyment 1**: per race and driver, the model score per lap, real
   tyre changes and alarms. It also has a field heatmap and the test table.
3. **Eksperyment 2**: the same view for Verstappen's Stage A and Stage B
   networks.
4. **Porównanie z artykułem**: the R0–R4 comparison with the paper and a
   race view.
5. **Odtworzenie wyścigu**: a race replay on a schematic track. Verstappen's
   predictions appear only once they would have been known.

The app reads the packs committed in `demo/`, so it needs no data download
and no training:

```sh
uv sync --locked --extra train --group app
uv run --group app streamlit run app/streamlit_app.py
```

## Reproduce

This needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The commands
come from the [runbook](docs/runbook.md); all of them except the downloads
work offline.

```sh
uv sync --locked --extra train
uv run pytest
```

Get the raw data snapshot from the
[data-v1 release](https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1),
check its hash, unpack it and verify it:

```sh
gh release download data-v1 --repo lyskawson/f1-pitstop --pattern 'v1.tar.gz*'
sha256sum -c v1.tar.gz.sha256        # macOS: shasum -a 256 -c v1.tar.gz.sha256
mkdir -p data/raw && tar -xzf v1.tar.gz -C data/raw
uv run --offline --no-sync pitstop verify-data --manifest data/raw/v1/manifest.json
```

Build the dataset, train one model and evaluate it on validation. Training
writes a new folder `runs/<run_id>/`; set `run_id` to that folder's name
before you evaluate:

```sh
uv run --offline --no-sync pitstop build-dataset --config configs/data.yaml --snapshot v1
uv run --offline --no-sync pitstop train --config configs/mlp.yaml
uv run --offline --no-sync pitstop evaluate \
  --predictions "runs/$run_id/predictions.parquet" \
  --samples data/processed/v1/samples.parquet \
  --data-manifest manifests/data.json \
  --output-dir "runs/$run_id"
```

The trained runs behind the reports are published as releases:

- `runs-v1`: experiment 1;
- `runs-v2-n2a`, `runs-v2-n2b` and `runs-v2-n2-test`: experiment 2;
- `runs-r1`: the paper comparison.

Each release holds a `.tar.gz` archive with its `.sha256` file. See the
[releases page](https://github.com/lyskawson/f1-pitstop/releases).

The test races were evaluated once for each experiment, with the team's
approval. **Do not re-run the locked test** (runbook, T12). Experiment 2 and
R1 keep single-use markers that refuse a second test run.

## Repository map

| Path | Contents |
| --- | --- |
| `src/pitstop/` | the package and `pitstop` CLI: ingest, labels, features, splits, datasets, models, training, evaluation, pack exporters |
| `app/` | the Streamlit dashboard, the race-replay player and screenshots |
| `demo/` | precomputed dashboard packs (`exp1`, `exp2`, `r1`, `replay`) |
| `reports/` | result reports and their JSON sources (every number above) |
| `docs/` | decisions, contracts, runbook, study plans and task briefs |
| `configs/` | data and model configs (`final/` for experiment 1, `v2/` for experiment 2 and R1) |
| `tests/` | offline pytest suite (no network) |
| `f1-pitstop-report/` | submodule with the Polish LaTeX report |

To build the report PDF, fetch the submodule, then run latexmk inside
`f1-pitstop-report/`. This needs TeX Live with pdfLaTeX and BibTeX:

```sh
git submodule update --init f1-pitstop-report
cd f1-pitstop-report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The output is `build/main.pdf`. The
[report repository](https://github.com/lyskawson/f1-pitstop-report) has the
details.

## Team and course

Aleksander Łyskawa, Artur Kręgiel and Michał Klamecki. Course: *Sieci
neuronowe* (Neural Networks), Politechnika Wrocławska, 2026. Supervisor:
dr hab. inż. Andrzej Rusiecki.

## Working on the project

- [PROJECT_STATE.md](PROJECT_STATE.md): current state and next steps
- [AGENTS.md](AGENTS.md): working rules
- [Decisions](docs/decisions.md), [contracts](docs/contracts.md) and the
  [runbook](docs/runbook.md)
- [Orchestrator handoff](docs/handoff/HANDOFF.md) and the
  [executor briefs](docs/handoff/prompts/)
