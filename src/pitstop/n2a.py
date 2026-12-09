"""N2a: experiment 2, Stage A. The v1 networks on all drivers with two race-situation inputs.

Phases, in order:
- `prepare` appends `position_gain` and `nearby_rival_pits_2_k` (k = 2 and 3) to the exact v1
  train and validation rows and windows, and records the cutoff and reproduction checks;
- `smoke` times one short fit and refits v1 MLP seed 42 on the 15 v1 inputs;
- `fit` trains MLP, GRU and TCN (v1 final configs, seeds 42-44) for each k, with v1 early
  stopping and thresholds on validation;
- `evaluate` scores validation for all drivers and for Verstappen next to the saved v1 runs,
  applies the D8 leak alarm and chooses k;
- `freeze` records the hashes of the chosen variant for Stage B.

The test split (2025 rounds 13-24) is never loaded, computed or scored here.
"""

import argparse
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.n2_data import GAIN, added_inputs, race_situation
from pitstop.s2 import _payload_hashes, publish_dir
from pitstop.s2_data import digest, verify_hashes
from pitstop.s3 import _resources

CONFIG = "configs/v2/n2a.yaml"
NETWORKS = ("mlp", "gru", "tcn")
INPUT = {"mlp": "tabular", "gru": "sequences", "tcn": "sequences"}
GROUPS = ("overall", "green", "sc_vsc", "special_tyre_rule")
CODE_FILES = (
    "src/pitstop/n2a.py",
    "src/pitstop/n2_data.py",
    "src/pitstop/s3_data.py",
    "src/pitstop/train.py",
    "src/pitstop/predict.py",
    "src/pitstop/metrics.py",
    "src/pitstop/evaluate.py",
    "src/pitstop/models/mlp.py",
    "src/pitstop/models/rnn.py",
    "src/pitstop/models/tcn.py",
    "uv.lock",
)


def load_config(path=CONFIG):
    path = ROOT / path
    return yaml.safe_load(path.read_text()) | {"config_file": str(path.relative_to(ROOT))}


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def _commit():
    return _git("rev-parse", "HEAD").stdout.strip()


def source_hashes(config):
    v1 = config["v1"]
    files = [
        config["config_file"],
        *config["networks"].values(),
        *CODE_FILES,
        v1["splits"],
        v1["roster"],
        f"{v1['raw']}/manifest.json",
        f"{v1['processed']}/preprocess.json",
    ]
    return {file: digest(ROOT / file) for file in dict.fromkeys(files)}


def variant(radius):
    return f"k{radius}"


# Models -------------------------------------------------------------------------------------


def model_names(config):
    return [f"{family}_s{seed}" for family in NETWORKS for seed in config["seeds"]]


def resolved_config(config, name):
    """The v1 final config of the family with the seed and the 17 (or 18) inputs."""
    family, _, seed = name.partition("_s")
    v1 = yaml.safe_load((ROOT / config["networks"][family]).read_text())
    model = {key: value for key, value in v1.items() if key not in ("data", "output_dir")}
    width = len(FEATURES) + 2 + (INPUT[family] == "sequences")
    model["architecture"] = model["architecture"] | {"input_size": width}
    if model["input"] != INPUT[family]:
        raise ValueError(f"{name} reads {model['input']}, expected {INPUT[family]}")
    return model | {"name": name, "seed": int(seed)}


def fit_model(model, folder, x_train, y_train, x_val, y_val):
    from pitstop.train import fit_torch, torch

    state, history = fit_torch(model, x_train, y_train, x_val, y_val)
    torch.save(state, folder / "model.pt")
    write_json(folder / "history.json", history)


def score_model(model, folder, x):
    from pitstop.train import _scores, build_model, torch

    module = build_model(model)
    module.load_state_dict(torch.load(folder / "model.pt", weights_only=True, map_location="cpu"))
    return _scores(module, torch.from_numpy(x))


# Prepare ------------------------------------------------------------------------------------


def _races(config):
    splits = read_json(ROOT / config["v1"]["splits"])["races"]
    return sorted(race for race, split in splits.items() if split in config["splits"])


def load_v1(config):
    """v1 samples and arrays of the train and validation rows only (test rows are dropped)."""
    processed = ROOT / config["v1"]["processed"]
    verify_hashes(processed, read_json(processed / "preprocess.json")["payload_sha256"])
    samples = pd.read_parquet(
        processed / "samples.parquet", filters=[("split", "in", config["splits"])]
    ).reset_index(drop=True)
    arrays = {}
    for kind in ("tabular", "sequences"):
        with np.load(processed / f"{kind}.npz", allow_pickle=False) as file:
            keep = np.isin(file["row_id"], samples.row_id)
            if not np.array_equal(file["row_id"][keep], samples.row_id):
                raise ValueError(f"v1 {kind} rows are not aligned with the samples")
            arrays[kind] = np.ascontiguousarray(file["X"][keep])
    if set(samples.split) != set(config["splits"]):
        raise ValueError("v1 samples must hold exactly the train and validation splits")
    return samples, arrays


def load_field(config):
    """Full-field raw laps of the train and validation races, the roster and the pairs."""
    raw = ROOT / config["v1"]["raw"]
    laps = pd.read_parquet(raw / "laps.parquet", filters=[("race_id", "in", _races(config))])
    roster = pd.read_csv(ROOT / config["v1"]["roster"], dtype=str)
    return laps, roster


def fit_scaling(values, train):
    """Mean and scale (ddof 0; 1 for a constant column) on training sample rows only."""
    std = values.loc[train].std(ddof=0)
    return {
        "columns": list(values.columns),
        "mean": values.loc[train].mean().tolist(),
        "scale": std.where(std > 0, 1.0).tolist(),
        "ddof": 0,
    }


def _scaled(features, scaling):
    columns = scaling["columns"]
    return (features[columns] - np.array(scaling["mean"])) / np.array(scaling["scale"])


def window_laps(samples, width):
    """Lap number of each window step t-width+1..t (as in v1 `windows.py`)."""
    return samples.lap_number.to_numpy()[:, None] - np.arange(width - 1, -1, -1)


def build_variant(samples, arrays, features, radius):
    """Append the two scaled inputs to the v1 rows and insert two channels before is_pad."""
    added = list(added_inputs(radius))
    train = samples.split.eq("train").to_numpy()
    keys = samples[list(KEY)]
    on_rows = keys.merge(features, on=list(KEY), how="left", validate="one_to_one")
    if on_rows[added].isna().any().any():
        raise ValueError("N2 inputs are missing for v1 sample rows")
    scaling = fit_scaling(on_rows[added], train)
    tabular = np.hstack([arrays["tabular"], _scaled(on_rows, scaling).to_numpy("float32")])

    v1 = arrays["sequences"]
    n, width, _ = v1.shape
    real = v1[..., -1] == 0
    lookup = pd.MultiIndex.from_frame(features[list(KEY)])
    steps = pd.MultiIndex.from_arrays(
        [
            np.repeat(samples.race_id.to_numpy(), width),
            np.repeat(samples.driver_number.to_numpy(), width),
            window_laps(samples, width).ravel(),
        ]
    )
    rows = lookup.get_indexer(steps).reshape(n, width)
    if (rows[real] < 0).any():
        raise ValueError("A real v1 window step has no N2 input value")
    values = _scaled(features, scaling).to_numpy("float32")
    extra = np.zeros((n, width, 2), dtype="float32")
    extra[real] = values[rows[real]]
    sequences = np.concatenate([v1[..., :-1], extra, v1[..., -1:]], axis=2)
    if not np.array_equal(sequences[:, -1, :-1], tabular):
        raise ValueError("A window's last step differs from its tabular row")
    preprocess = {
        "feature_order": [*FEATURES, *added],
        "sequence_channels": [*FEATURES, *added, "is_pad"],
        "v1_inputs": "unchanged bytes of data/processed/v1 train and validation rows",
        "fit_split": "train",
        "fit_rows": int(train.sum()),
        "scaling": scaling,
    }
    return tabular.astype("float32"), sequences, preprocess


def cutoff_audit(laps, roster, samples, features, rows, seed, radii):
    """Recompute seeded training rows of any driver from data truncated at T = Time(t)."""
    training = samples.loc[samples.split.eq("train"), list(KEY)]
    drawn = training.sample(n=min(rows, len(training)), random_state=seed)
    expected = drawn.merge(features, on=list(KEY), validate="one_to_one").set_index(list(KEY))
    columns = [GAIN, *(added_inputs(radius)[1] for radius in radii)]
    by_race = dict(tuple(laps.groupby("race_id")))
    for race, driver, lap in expected.index:
        current = by_race[race]
        own = current.DriverNumber.eq(driver) & current.LapNumber.eq(lap)
        cutoff = current.loc[own & ~current.FastF1Generated, "Time"].item()
        prefix = current.loc[current.Time.le(cutoff)].copy()
        prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
        pair = pd.DataFrame({"race_id": [race], "driver_number": [driver]})
        row = race_situation(prefix, roster, pair, radii).set_index(list(KEY))
        np.testing.assert_allclose(
            row.loc[(race, driver, lap), columns].to_numpy(float),
            expected.loc[(race, driver, lap), columns].to_numpy(float),
            rtol=0,
            atol=1e-6,
        )
    return {
        "checked": len(expected),
        "drivers": int(drawn.driver_number.nunique()),
        "races": int(drawn.race_id.nunique()),
        "seed": seed,
        "atol": 1e-6,
        "inputs": columns,
        "truncation": "all cars' laps with Time <= T; PitInTime > T set to missing",
    }


def s3_reproduction(features):
    """Verstappen's k = 2 values equal the frozen S3 traffic inputs on every S3 key."""
    path = ROOT / "data/processed/v2/s3/features.parquet"
    frozen = pd.read_parquet(path)
    joined = frozen.merge(features, on=list(KEY), how="left", suffixes=("_s3", ""))
    pairs = {
        "position_gain_s3": GAIN,
        "nearby_rival_pits_2": added_inputs(2)[1],
        **{f"{c}_s3": c for c in ("gain_observed", "nearby_candidates", "nearby_unavailable")},
    }
    equal = {
        mine: bool(np.array_equal(joined[s3].to_numpy(float), joined[mine].to_numpy(float)))
        for s3, mine in pairs.items()
    }
    if not all(equal.values()):
        raise ValueError(f"N2 k = 2 values differ from the frozen S3 inputs: {equal}")
    return {"s3_features_sha256": digest(path), "rows": len(frozen), "equal": equal}


def coverage(samples, features, radii):
    rows = samples[[*KEY, "split", "y"]].merge(features, on=list(KEY), validate="one_to_one")
    result = {}
    for split, part in rows.groupby("split"):
        entry = {
            "rows": len(part),
            "positives": int(part.y.sum()),
            "gain_observed": float(part.gain_observed.mean()),
            "mean_position_gain": float(part[GAIN].mean()),
            "rows_with_unavailable_entry": int(part.nearby_unavailable.gt(0).sum()),
        }
        for radius in radii:
            name = added_inputs(radius)[1]
            entry[f"{name}_nonzero"] = float(part[name].gt(0).mean())
            entry[f"{name}_positive_rate_when_nonzero"] = float(part.loc[part[name].gt(0)].y.mean())
        result[split] = entry
    return result


def prepare(config):
    """Compute, check and freeze the inputs of both variants before any fit."""
    start = time.perf_counter()
    hashes = source_hashes(config)
    samples, arrays = load_v1(config)
    laps, roster = load_field(config)
    pairs = samples[["race_id", "driver_number"]].drop_duplicates()
    radii = config["radii"]
    features = race_situation(laps, roster, pairs, radii)
    with publish_dir(ROOT / config["paths"]["processed"]) as stage:
        features.to_parquet(stage / "features.parquet", index=False)
        samples.to_parquet(stage / "samples.parquet", index=False)
        windows = {}
        for radius in radii:
            folder = stage / variant(radius)
            folder.mkdir()
            tabular, sequences, preprocess = build_variant(samples, arrays, features, radius)
            row_id = samples.row_id.to_numpy()
            np.savez_compressed(folder / "tabular.npz", row_id=row_id, X=tabular)
            np.savez_compressed(folder / "sequences.npz", row_id=row_id, X=sequences)
            write_json(folder / "preprocess.json", preprocess)
            windows[variant(radius)] = {
                "shape": list(sequences.shape),
                "padded_steps": int(sequences[..., -1].sum()),
            }
        record = {
            "producer_commit": _commit(),
            "source_hashes": hashes,
            "races": {
                split: sorted(part.race_id.unique()) for split, part in samples.groupby("split")
            },
            "rows": samples.groupby("split").size().to_dict(),
            "positives": samples.groupby("split").y.sum().astype(int).to_dict(),
            "feature_rows": len(features),
            "windows": windows,
            "coverage": coverage(samples, features, radii),
            "s3_reproduction_verstappen_k2": s3_reproduction(features),
            "cutoff_audit": cutoff_audit(
                laps, roster, samples, features, **config["cutoff_audit"], radii=radii
            ),
            "resources": _resources(start),
            "payloads": _payload_hashes(stage),
        }
        verify_hashes(ROOT, hashes)
        write_json(stage / "inputs.json", record)
    return {key: record[key] for key in ("rows", "positives", "cutoff_audit", "resources")}


def verified_inputs(config, radius):
    processed = ROOT / config["paths"]["processed"]
    record = read_json(processed / "inputs.json")
    if source_hashes(config) != record["source_hashes"]:
        verify_hashes(ROOT, record["source_hashes"])
        raise ValueError("N2a source file set differs from the producer of the inputs")
    verify_hashes(processed, record["payloads"])
    samples = pd.read_parquet(processed / "samples.parquet")
    arrays = {}
    for kind in ("tabular", "sequences"):
        with np.load(processed / variant(radius) / f"{kind}.npz", allow_pickle=False) as file:
            if not np.array_equal(file["row_id"], samples.row_id):
                raise ValueError(f"N2a {kind} rows are not aligned with the samples")
            arrays[kind] = file["X"]
    return samples, arrays


# Fit ----------------------------------------------------------------------------------------


def _rows(samples):
    return samples.split.eq("train").to_numpy(), samples.split.eq("val").to_numpy()


def smoke(config):
    """One short fit for time and memory, and a v1 MLP seed 42 refit on the 15 v1 inputs."""
    from pitstop.metrics import select_threshold

    start = time.perf_counter()
    spec = config["smoke"]
    samples, arrays = verified_inputs(config, spec["radius"])
    y = samples.y.to_numpy()
    train, val = _rows(samples)
    model = resolved_config(config, spec["model"])
    model["training"] = model["training"] | {"max_epochs": spec["max_epochs"]}
    x = arrays[model["input"]]
    result = {"model": spec["model"], "radius": spec["radius"], "max_epochs": spec["max_epochs"]}
    with TemporaryDirectory() as temp:
        fit_model(model, Path(temp), x[train], y[train], x[val], y[val])
        scores = score_model(model, Path(temp), x[val])
    result |= {"finite_scores": bool(np.isfinite(scores).all()), "resources": _resources(start)}

    # Pipeline check: the same loop on the 15 v1 inputs reproduces the v1 MLP seed 42 run.
    from sklearn.metrics import average_precision_score

    start = time.perf_counter()
    v1 = yaml.safe_load((ROOT / config["networks"]["mlp"]).read_text()) | {"seed": 42}
    x15 = np.ascontiguousarray(arrays["tabular"][:, : len(FEATURES)])
    with TemporaryDirectory() as temp:
        fit_model(v1, Path(temp), x15[train], y[train], x15[val], y[val])
        scores = score_model(v1, Path(temp), x15[val])
    runs = read_json(ROOT / config["v1"]["validation"])["runs"]
    saved = next(r for r in runs if r["model"] == "mlp" and r["seed"] == 42)
    result["v1_mlp_s42_refit"] = {
        "validation_average_precision": float(average_precision_score(y[val], scores)),
        "validation_f1": select_threshold(y[val], scores)[1],
        "saved_v1_average_precision": saved["average_precision"],
        "saved_v1_f1": saved["f1"],
        "resources": _resources(start),
    }
    path = ROOT / config["paths"]["runs"] / "smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    return result


def fit(config):
    """Fit every network for every k; a completed fit folder is kept and not refitted."""
    from pitstop.metrics import select_threshold

    runs = ROOT / config["paths"]["runs"] / "fits"
    for radius in config["radii"]:
        samples, arrays = verified_inputs(config, radius)
        y = samples.y.to_numpy()
        train, val = _rows(samples)
        for name in model_names(config):
            folder = runs / variant(radius) / name
            if (folder / "done.json").exists():
                continue
            if folder.exists():
                shutil.rmtree(folder)  # an interrupted fit restarts from scratch
            folder.mkdir(parents=True)
            start = time.perf_counter()
            model = resolved_config(config, name)
            write_json(folder / "config.json", model)
            x = arrays[model["input"]]
            fit_model(model, folder, x[train], y[train], x[val], y[val])
            scores = score_model(model, folder, x[val])
            threshold, f1 = select_threshold(y[val], scores)
            write_json(
                folder / "threshold.json",
                {"threshold": threshold, "chosen_on": "val", "validation_f1": f1},
            )
            samples.loc[val, [*KEY, "y"]].assign(score=scores.astype("float64")).to_parquet(
                folder / "val.parquet", index=False
            )
            write_json(
                folder / "done.json",
                {
                    "inputs_sha256": digest(ROOT / config["paths"]["processed"] / "inputs.json"),
                    "code_commit": _commit(),
                    "resources": _resources(start),
                },
            )
            print(name, variant(radius), threshold, f1, flush=True)
    return {"fits": len(model_names(config)) * len(config["radii"])}


# Evaluate -----------------------------------------------------------------------------------


def _focal_rows(samples, roster, driver_id):
    focal = roster.loc[roster.driver_id.eq(driver_id), ["race_id", "driver_number"]]
    keys = pd.MultiIndex.from_frame(samples[["race_id", "driver_number"]])
    return keys.isin(pd.MultiIndex.from_frame(focal))


def _measures(rows, threshold, bootstrap):
    """v1 groups (overall, green, SC/VSC, special tyre rule) with race bootstrap and D8 audit."""
    from pitstop.evaluate import _audit, _evaluate_groups

    groups, _ = _evaluate_groups(rows, threshold, bootstrap["samples"], bootstrap["seed"])
    return {"groups": groups, "leakage_audit": _audit(groups, synthetic=False)}


def _summary(groups):
    """The values of one run that the report tables show."""
    overall = groups["overall"]
    ci = overall["confidence_intervals"]["average_precision"]
    events = overall["events"]
    return {
        "average_precision": overall["average_precision"],
        "average_precision_95": [ci["lower"], ci["upper"]],
        "prevalence": overall["prevalence"],
        "f1": overall["f1"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "event_k1_f1": events["1"]["f1"],
        "event_k1_recall": events["1"]["recall"],
        "event_k1_precision": events["1"]["precision"],
        "event_k1_false_alarms_per_race": events["1"]["false_alarms_per_race"],
        "event_k2_f1": events["2"]["f1"],
        "green_average_precision": groups["green"]["average_precision"],
        "sc_vsc_average_precision": groups["sc_vsc"]["average_precision"],
        "threshold": overall["threshold"],
    }


def _v1_runs(config, samples):
    """Saved v1 validation predictions and frozen thresholds of the nine final network runs."""
    runs = {}
    for run_id in read_json(ROOT / config["v1"]["final_runs"]):
        family, seed = run_id.split("_")[1], int(run_id.split("_")[2][1:])
        if family not in NETWORKS:
            continue
        folder = ROOT / "runs" / run_id
        predictions = pd.read_parquet(
            folder / "predictions.parquet", filters=[("split", "==", "val")]
        )
        rows = samples.loc[samples.split.eq("val"), [*KEY, "y"]].merge(
            predictions[[*KEY, "y", "score"]], on=[*KEY, "y"], how="left", validate="one_to_one"
        )
        if rows.score.isna().any() or len(predictions) != len(rows):
            raise ValueError(f"v1 validation predictions differ from the samples: {run_id}")
        threshold = read_json(folder / "threshold.json")["threshold"]
        runs[f"{family}_s{seed}"] = {"run_id": run_id, "scores": rows.score, "threshold": threshold}
    return runs


def _check_v1(summary, saved):
    """Recomputed v1 values must equal the saved validation report."""
    pairs = {
        "average_precision": "average_precision",
        "f1": "f1",
        "event_k1_f1": "event_k1_f1",
        "event_k1_false_alarms_per_race": "event_k1_false_alarms_per_race",
        "green_average_precision": "green_average_precision",
        "sc_vsc_average_precision": "sc_vsc_average_precision",
    }
    for mine, theirs in pairs.items():
        if not np.isclose(summary[mine], saved[theirs], rtol=0, atol=1e-12):
            raise ValueError(f"Recomputed v1 {mine} differs from validation-v1.json")


def evaluate(config):
    """Validation results of both variants and v1, the D8 alarm and the choice of k."""
    from pitstop.metrics import paired_bootstrap

    start = time.perf_counter()
    bootstrap = config["bootstrap"]
    radius = config["radii"][0]
    samples, _ = verified_inputs(config, radius)
    _, roster = load_field(config)
    val = samples.loc[samples.split.eq("val")].reset_index(drop=True)
    focal = _focal_rows(val, roster, config["focal_driver"])
    base = val[[*KEY, "split", "y", "sc", "vsc", "special_tyre_rule"]]
    saved = read_json(ROOT / config["v1"]["validation"])["runs"]

    def scored(scores, threshold):
        rows = base.assign(score=np.asarray(scores, dtype="float64"))
        return {
            "all_drivers": (rows, _measures(rows, threshold, bootstrap)),
            "verstappen": (rows.loc[focal], _measures(rows.loc[focal], threshold, bootstrap)),
        }

    results = {"v1": {}}
    v1_rows = {}
    for name, run in _v1_runs(config, samples).items():
        measured = scored(run["scores"], run["threshold"])
        v1_rows[name] = {scope: rows for scope, (rows, _) in measured.items()}
        family, seed = name.split("_s")
        saved_run = next(r for r in saved if r["model"] == family and r["seed"] == int(seed))
        _check_v1(_summary(measured["all_drivers"][1]["groups"]), saved_run)
        results["v1"][name] = {
            "run_id": run["run_id"],
            "threshold": run["threshold"],
            **{scope: m for scope, (_, m) in measured.items()},
        }

    runs = ROOT / config["paths"]["runs"] / "fits"
    for radius in config["radii"]:
        block = {}
        for name in model_names(config):
            folder = runs / variant(radius) / name
            predictions = pd.read_parquet(folder / "val.parquet")
            if not predictions[[*KEY, "y"]].equals(val[[*KEY, "y"]]):
                raise ValueError(f"Validation keys differ for {variant(radius)} {name}")
            threshold = read_json(folder / "threshold.json")["threshold"]
            measured = scored(predictions.score, threshold)
            entry = {"threshold": threshold, **{s: m for s, (_, m) in measured.items()}}
            entry["minus_v1"] = {
                scope: paired_bootstrap(
                    rows,
                    v1_rows[name][scope],
                    threshold,
                    results["v1"][name]["threshold"],
                    bootstrap_samples=bootstrap["samples"],
                    seed=bootstrap["seed"],
                )
                for scope, (rows, _) in measured.items()
            }
            block[name] = entry
        results[variant(radius)] = block

    alarms = {
        f"{block} {name} {scope}": measures[scope]["leakage_audit"]["evidence"]
        for block, models in results.items()
        for name, measures in models.items()
        for scope in ("all_drivers", "verstappen")
        if measures[scope]["leakage_audit"]["required"]
    }
    means = {
        variant(radius): float(
            np.mean(
                [
                    results[variant(radius)][name]["all_drivers"]["groups"]["overall"][
                        "average_precision"
                    ]
                    for name in model_names(config)
                ]
            )
        )
        for radius in config["radii"]
    }
    best = max(means.values())
    chosen = min(r for r in config["radii"] if means[variant(r)] == best)
    result = {
        "task": "N2a",
        "split": "val",
        "inputs_sha256": digest(ROOT / config["paths"]["processed"] / "inputs.json"),
        "code_commit": _commit(),
        "bootstrap": bootstrap | {"unit": "race", "level": 0.95},
        "focal_driver": config["focal_driver"],
        "rows": {"all_drivers": len(val), "verstappen": int(focal.sum())},
        "d8_leakage_alarm": {"required": bool(alarms), "triggered": alarms},
        "selection": {
            "rule": config["selection"],
            "mean_validation_average_precision": means,
            "chosen_radius": chosen,
        },
        "summary": {
            block: {
                name: {
                    scope: _summary(m[scope]["groups"]) for scope in ("all_drivers", "verstappen")
                }
                for name, m in models.items()
            }
            for block, models in results.items()
        },
        "results": results,
        "resources": _resources(start),
    }
    path = ROOT / config["paths"]["runs"] / "validation.json"
    write_json(path, result)
    return {"d8_alarm": result["d8_leakage_alarm"], "selection": result["selection"]}


# Freeze -------------------------------------------------------------------------------------


def _tracked_and_committed(path):
    if _git("ls-files", "--error-unmatch", path).returncode != 0:
        raise ValueError(f"Not tracked by Git: {path}")
    if _git("diff", "--quiet", "HEAD", "--", path).returncode != 0:
        raise ValueError(f"Differs from the committed version: {path}")


def freeze(config):
    """Hash config, inputs, scaler, models and thresholds of the chosen variant."""
    if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ValueError("Freeze needs a clean tracked tree")
    runs = ROOT / config["paths"]["runs"]
    validation = read_json(runs / "validation.json")
    if validation["d8_leakage_alarm"]["required"]:
        raise ValueError("D8 leak alarm on validation: audit before any freeze")
    radius = validation["selection"]["chosen_radius"]
    processed = ROOT / config["paths"]["processed"]
    record = read_json(processed / "inputs.json")
    verified_inputs(config, radius)
    name = variant(radius)
    models = {}
    for model in model_names(config):
        folder = runs / "fits" / name / model
        if read_json(folder / "config.json") != resolved_config(config, model):
            raise ValueError(f"{model} config differs from the N2a config")
        models[model] = {
            "model_dir": str(folder.relative_to(ROOT)),
            "threshold": read_json(folder / "threshold.json")["threshold"],
            "threshold_chosen_on": "val",
            "config": read_json(folder / "config.json"),
            "files_sha256": {
                file: digest(folder / file)
                for file in ("config.json", "model.pt", "history.json", "threshold.json")
            },
        }
    result = {
        "task": "N2a",
        "status": "FROZEN; the test split was not read",
        "frozen_on": datetime.now(UTC).date().isoformat(),
        "code_commit": _commit(),
        "config": {"path": config["config_file"], "sha256": digest(ROOT / config["config_file"])},
        "chosen_radius": radius,
        "selection": validation["selection"],
        "source_hashes": record["source_hashes"],
        "inputs": {
            "processed_dir": config["paths"]["processed"],
            "inputs_sha256": digest(processed / "inputs.json"),
            "payloads": {
                file: sha
                for file, sha in record["payloads"].items()
                if "/" not in file or file.startswith(f"{name}/")
            },
            "feature_order": read_json(processed / name / "preprocess.json")["feature_order"],
        },
        "scaler": {
            "path": f"{config['paths']['processed']}/{name}/preprocess.json",
            "sha256": digest(processed / name / "preprocess.json"),
            "scaling": read_json(processed / name / "preprocess.json")["scaling"],
        },
        "validation": {
            "path": f"{config['paths']['runs']}/validation.json",
            "sha256": digest(runs / "validation.json"),
        },
        "models": models,
    }
    path = ROOT / config["freeze"]
    if path.exists():
        raise FileExistsError(f"N2a freeze already written: {path}")
    write_json(path, result)
    return {"freeze": config["freeze"], "sha256": digest(path), "chosen_radius": radius}


def freeze_check(config):
    """Recompute every hash the N2a freeze binds."""
    record = read_json(ROOT / config["freeze"])
    _tracked_and_committed(config["freeze"])
    verify_hashes(ROOT, record["source_hashes"])
    verify_hashes(ROOT, {record["config"]["path"]: record["config"]["sha256"]})
    processed = ROOT / record["inputs"]["processed_dir"]
    verify_hashes(processed, {"inputs.json": record["inputs"]["inputs_sha256"]})
    verify_hashes(processed, record["inputs"]["payloads"])
    verify_hashes(ROOT, {record["scaler"]["path"]: record["scaler"]["sha256"]})
    verify_hashes(ROOT, {record["validation"]["path"]: record["validation"]["sha256"]})
    for name, model in record["models"].items():
        verify_hashes(ROOT / model["model_dir"], model["files_sha256"])
        if model["config"] != resolved_config(config, name):
            raise ValueError(f"Freeze mismatch for the {name} config")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "smoke": smoke, "fit": fit, "evaluate": evaluate}
    actions |= {"freeze": freeze, "freeze-check": freeze_check}
    parser.add_argument("phase", choices=actions)
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    result = actions[args.phase](load_config(args.config))
    print(result if args.phase != "freeze-check" else "N2a freeze verified")


if __name__ == "__main__":
    main()
