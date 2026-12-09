"""N1: the v1 networks (MLP, GRU, TCN) and baselines for Verstappen on the frozen traffic17 inputs.

Phases, in order: `prepare` builds tabular rows and 15-lap windows for the fit, 2024 selection
and 2025 rounds 1-12 blocks from the frozen S3/U2 inputs and scalers; `smoke` times one short
fit; `fit` trains every model and freezes its 2024 stopping point and threshold; `freeze` writes
the tracked freeze record; `historical` scores the frozen models once on 2025 rounds 1-12.
`test` scores 2025 rounds 13-24 once and only with a tracked human approval bound to the freeze.
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from pitstop import s2, s3, u3
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import METADATA, digest, verify_hashes
from pitstop.s3_data import BUNDLES

CONFIG = "configs/v2/n1.yaml"
NETWORKS = ("mlp", "gru", "tcn")
INPUTS = {"mlp": "tabular", "gru": "sequences", "tcn": "sequences", "logreg": "tabular"}
INPUTS |= {"lightgbm": "tabular", "constant": "tabular"}
BLOCKS = ("fit", "selection", "historical")
TEST = "test"
CODE_FILES = (
    "src/pitstop/n1.py",
    "src/pitstop/u3.py",
    "src/pitstop/u3_metrics.py",
    "src/pitstop/models/rnn.py",
    "src/pitstop/models/tcn.py",
    *s3.CODE_FILES,
)


def load_config(path=CONFIG):
    path = ROOT / path
    return yaml.safe_load(path.read_text()) | {"config_file": str(path.relative_to(ROOT))}


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


# Models -------------------------------------------------------------------------------------


def model_names(config):
    """Network names carry their seed (mlp_s42); baselines are fitted once."""
    names = []
    for family, spec in config["models"].items():
        if spec["role"] == "main":
            names += [f"{family}_s{seed}" for seed in config["seeds"]]
        else:
            names.append(family)
    return names


def resolved_config(config, name):
    """The v1 config file with the N1 inputs: only input_size (and the seed for networks) change."""
    family, _, seed = name.partition("_s")
    v1 = yaml.safe_load((ROOT / config["models"][family]["config"]).read_text())
    model = {key: value for key, value in v1.items() if key not in ("data", "output_dir")}
    model |= {"name": name, "bundle": config["bundle"]}
    if seed:
        model["seed"] = int(seed)
    if family in NETWORKS:
        width = len(BUNDLES[config["bundle"]]) + (INPUTS[family] == "sequences")
        model["architecture"] = model["architecture"] | {"input_size": width}
        if INPUTS[family] == "sequences" and model["architecture"]["window"] != config["window"]:
            raise ValueError(f"{name} window differs from the N1 window")
    if model["input"] != INPUTS[family]:
        raise ValueError(f"{name} reads {model['input']}, expected {INPUTS[family]}")
    return model


def fit_model(model, folder, x_train, y_train, x_val, y_val):
    from pitstop.train import baselines, fit_torch, torch

    if model["model"] in NETWORKS:
        state, history = fit_torch(model, x_train, y_train, x_val, y_val)
        torch.save(state, folder / "model.pt")
    else:
        fitted, history = baselines.fit(model, x_train, y_train, x_val, y_val)
        baselines.save(fitted, model["model"], folder)
    write_json(folder / "history.json", history)


def score_model(model, folder, x):
    from pitstop.train import _scores, baselines, build_model, torch

    if model["model"] in NETWORKS:
        module = build_model(model)
        state = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        module.load_state_dict(state)
        return _scores(module, torch.from_numpy(x))
    return np.asarray(baselines.score(baselines.load(model["model"], folder), x))


# Windows ------------------------------------------------------------------------------------


def window_sources(samples, width):
    """Row index of each window step t-width+1..t of the same race and driver; -1 is padding.

    As in v1 `windows.py`, a window stops at the first missing lap, so it never crosses a race
    or driver boundary and never reads a lap after t.
    """
    index = pd.MultiIndex.from_frame(samples[list(KEY)])
    sources = np.full((len(samples), width), -1, dtype=np.int64)
    real = np.ones(len(samples), dtype=bool)
    for back in range(width):
        wanted = samples[list(KEY)].assign(lap_number=samples.lap_number.to_numpy() - back)
        rows = index.get_indexer(pd.MultiIndex.from_frame(wanted))
        real &= rows >= 0
        sources[real, width - 1 - back] = rows[real]
    return sources


def build_windows(x, sources):
    """float32 [N, width, inputs + 1] windows of scaled rows, left zero padding and is_pad last."""
    windows = np.zeros((*sources.shape, x.shape[1] + 1), dtype="float32")
    real = sources >= 0
    windows[real, :-1] = x[sources[real]]
    windows[..., -1] = ~real
    return windows


def check_windows(samples, x, sources, windows):
    """Last step equals the tabular row; every real step is lap t-k of the same race and driver."""
    n, width = sources.shape
    real = sources >= 0
    if not (sources[:, -1] == np.arange(n)).all() or not np.array_equal(windows[:, -1, :-1], x):
        raise ValueError("A window's last step differs from its tabular row")
    if (np.diff(real.astype(int), axis=1) < 0).any():
        raise ValueError("Window padding must be on the left only")
    for column in KEY[:2]:
        values = samples[column].to_numpy()
        if not (values[sources[real]] == np.broadcast_to(values[:, None], real.shape)[real]).all():
            raise ValueError(f"A window crosses a {column} boundary")
    laps = samples.lap_number.to_numpy()
    expected = laps[:, None] - np.arange(width - 1, -1, -1)
    if not (laps[sources[real]] == expected[real]).all():
        raise ValueError("A window step is not the expected earlier lap (or reads after t)")
    first = laps - real.sum(axis=1) + 1
    return {
        "windows": n,
        "full": int(real.all(axis=1).sum()),
        "padded": int((~real[:, 0]).sum()),
        "padded_after_a_missing_row": int(((~real[:, 0]) & (first > 1)).sum()),
    }


# Prepare ------------------------------------------------------------------------------------


def _source_hashes(config):
    files = [
        config["config_file"],
        config["u3_config"],
        config["s3_config"],
        u3.load_config(config["u3_config"])["freeze"],
        *(spec["config"] for spec in config["models"].values()),
        *CODE_FILES,
    ]
    return {file: digest(ROOT / file) for file in dict.fromkeys(files)}


def _historical_rows(config, freeze, s2_config):
    """Rebuild 2025 rounds 1-12 with the frozen U3 path and check focal15 against frozen S2."""
    u3_config = u3.load_config(config["u3_config"])
    races = u3.block_race_list(s2_config, u3_config["blocks"]["historical"])
    built = u3.build_block(s2_config, "historical", races)
    audit = u3.cutoff_audit(built, u3_config["cutoff_audit"])
    xs = u3.matrices(built["rows"], freeze, u3_config["candidate"])
    rows = built["rows"][METADATA].reset_index(drop=True)
    _, s2_bundles = s2._verified_inputs(s2_config)
    focal, focal_x = s2_bundles["focal15"]
    keep = focal.block.eq("historical").to_numpy()
    frozen = focal.loc[keep, METADATA].reset_index(drop=True)
    equal = rows.equals(frozen) and np.array_equal(
        xs["traffic17"][:, : len(FEATURES)], focal_x[keep]
    )
    if not equal:
        raise ValueError("Rebuilt 2025 rounds 1-12 rows differ from the frozen S2 focal15 rows")
    return rows, xs["traffic17"], built["eligibility"], audit


def prepare(config):
    """Freeze tabular and window inputs for every block before any fit consumes them."""
    u3_config = u3.load_config(config["u3_config"])
    freeze, s2_config = u3.freeze_check(u3_config)
    _, bundles = s3._verified_inputs(s3.load_config(config["s3_config"]))
    samples, x = bundles[config["bundle"]]
    scaler = ROOT / s3.load_config(config["s3_config"])["paths"]["processed"]
    scaler = scaler / config["bundle"] / "preprocess.json"
    candidate = freeze["models"][u3_config["candidate"]]["input_bundle"]
    if read_json(scaler) != candidate["scaler"] or digest(scaler) != candidate["scaler_sha256"]:
        raise ValueError("The S3 traffic17 scaler differs from the U2 freeze")
    hashes = _source_hashes(config)
    history_rows, history_x, eligibility, audit = _historical_rows(config, freeze, s2_config)

    rows = pd.concat([samples.drop(columns="row_id"), history_rows], ignore_index=True)
    rows.insert(0, "row_id", np.arange(len(rows), dtype="int64"))
    x = np.ascontiguousarray(np.vstack([x, history_x]), dtype="float32")
    if rows.duplicated(list(KEY)).any() or list(rows.block.unique()) != list(BLOCKS):
        raise ValueError("N1 rows must be unique keys in fit, selection, historical order")
    sources = window_sources(rows, config["window"])
    windows = build_windows(x, sources)
    window_check = check_windows(rows, x, sources, windows)

    with s2.publish_dir(ROOT / config["paths"]["processed"]) as stage:
        rows.to_parquet(stage / "samples.parquet", index=False)
        np.savez_compressed(stage / "tabular.npz", row_id=rows.row_id.to_numpy(), X=x)
        np.savez_compressed(stage / "sequences.npz", row_id=rows.row_id.to_numpy(), X=windows)
        record = {
            "producer_commit": _git("rev-parse", "HEAD").stdout.strip(),
            "source_hashes": hashes,
            "payloads": s2._payload_hashes(stage),
            "feature_order": list(BUNDLES[config["bundle"]]),
            "sequence_channels": [*BUNDLES[config["bundle"]], "is_pad"],
            "window": config["window"],
            "scaler": {"path": str(scaler.relative_to(ROOT)), "sha256": digest(scaler)},
            "blocks": {
                block: {
                    "rows": int(part.shape[0]),
                    "positives": int(part.y.sum()),
                    "races": sorted(part.race_id.unique()),
                }
                for block, part in rows.groupby("block", sort=False)
            },
            "windows": {
                block: check_windows(
                    part.reset_index(drop=True),
                    x[part.index],
                    window_sources(part.reset_index(drop=True), config["window"]),
                    windows[part.index],
                )
                for block, part in rows.groupby("block", sort=False)
            }
            | {"all": window_check},
            "historical_eligibility": eligibility,
            "historical_cutoff_audit": audit,
            "historical_equals_frozen_s2_focal15": True,
        }
        verify_hashes(ROOT, hashes)
        write_json(stage / "inputs.json", record)
    return record["blocks"]


def verified_inputs(config):
    processed = ROOT / config["paths"]["processed"]
    record = read_json(processed / "inputs.json")
    if _source_hashes(config) != record["source_hashes"]:
        verify_hashes(ROOT, record["source_hashes"])
        raise ValueError("N1 source file set differs from the frozen producer")
    verify_hashes(processed, record["payloads"])
    samples = pd.read_parquet(processed / "samples.parquet")
    arrays = {}
    for kind in ("tabular", "sequences"):
        with np.load(processed / f"{kind}.npz", allow_pickle=False) as file:
            if not np.array_equal(file["row_id"], samples.row_id):
                raise ValueError(f"N1 {kind} rows are not aligned with the samples")
            arrays[kind] = file["X"]
    sources = window_sources(samples, config["window"])
    check_windows(samples, arrays["tabular"], sources, arrays["sequences"])
    return samples, arrays


# Fit and measures ---------------------------------------------------------------------------


def _rules(config):
    freeze = read_json(ROOT / u3.load_config(config["u3_config"])["freeze"])
    return {key: freeze[key] for key in ("primary_measure", "interval", "bootstrap")}


def evaluate(config, predictions, thresholds, bootstrap, built=None):
    """S2/S3 secondary measures, the U1 timely rate and outcome per network seed and comparator."""
    from pitstop.metrics import paired_bootstrap
    from pitstop.u3_metrics import (
        false_alarms_per_race,
        outcome,
        paired_timely_bootstrap,
        race_timing,
        timely_rate,
        unresolved_visits,
    )

    rules = _rules(config)
    summary = s3.comparison(predictions, thresholds, {}, bootstrap)
    leakage = summary["leakage_audit"]["required"]
    primary = {}
    for name, frame in predictions.items():
        _, counts = race_timing(frame, thresholds[name])
        primary[name] = {
            "timely_rate": timely_rate(counts),
            "false_alarms_per_race": false_alarms_per_race(counts),
        }
    limit = rules["primary_measure"]["false_alarm_limit_per_eligible_race"]
    comparisons = {}
    for left in (n for n in predictions if n.partition("_s")[0] in NETWORKS):
        for right in config["comparators"]:
            pair = (predictions[left], predictions[right], thresholds[left], thresholds[right])
            timely = paired_timely_bootstrap(
                *pair,
                draws=rules["bootstrap"]["draws"],
                seed=rules["bootstrap"]["seed"],
                level=rules["interval"]["level"],
            )
            comparisons[f"{left} minus {right}"] = {
                "timely_rate": timely,
                "outcome": outcome(timely, primary[left]["false_alarms_per_race"], limit, leakage),
                "secondary_95": paired_bootstrap(
                    *pair, bootstrap_samples=bootstrap["samples"], seed=bootstrap["seed"]
                ),
            }
    result = {
        "rules": rules,
        "primary": primary,
        "comparisons": comparisons,
        "seed_summary": seed_summary(config, summary["models"], primary, comparisons),
        "secondary": summary,
        "leakage_audit": summary["leakage_audit"],
    }
    if built is not None:
        result["unresolved_visits"] = unresolved_visits(
            built["evidence"], built["visits"], predictions, thresholds
        )
    return result


def seed_summary(config, models, primary, comparisons):
    """Per network: every seed's values, their plain mean and the outcome counts per comparator."""
    result = {}
    for family in NETWORKS:
        names = [f"{family}_s{seed}" for seed in config["seeds"]]
        if not all(name in models for name in names):
            continue
        values = {
            name: {
                "average_precision": models[name]["groups"]["overall"]["average_precision"],
                "f1": models[name]["groups"]["overall"]["f1"],
                **primary[name],
                **{
                    key: models[name]["alert_timing"][key]
                    for key in ("detected", "timely", "late", "early", "missed", "false_alarms")
                },
            }
            for name in names
        }
        means = {}
        for key in values[names[0]]:
            column = [v[key] for v in values.values()]
            means[key] = None if None in column else float(np.mean(column))
        outcomes = {}
        for right in config["comparators"]:
            found = [comparisons[f"{name} minus {right}"]["outcome"] for name in names]
            outcomes[right] = {"per_seed": dict(zip(names, found, strict=True))}
            outcomes[right] |= {kind: found.count(kind) for kind in sorted(set(found))}
        result[family] = {"seeds": values, "mean": means, "outcomes": outcomes}
    return result


def smoke(config):
    """One short CPU fit in a temporary directory to measure time and memory."""
    start = time.perf_counter()
    samples, arrays = verified_inputs(config)
    name = config["smoke"]["model"]
    model = resolved_config(config, name)
    model["training"] = model["training"] | {"max_epochs": config["smoke"]["max_epochs"]}
    x, y = arrays[model["input"]], samples.y.to_numpy()
    fit_rows, val_rows = (
        samples.block.eq("fit").to_numpy(),
        samples.block.eq("selection").to_numpy(),
    )
    with (
        TemporaryDirectory() as temp,
        s2.publish_dir(ROOT / config["paths"]["runs"] / "smoke") as stage,
    ):
        folder = Path(temp)
        fit_model(model, folder, x[fit_rows], y[fit_rows], x[val_rows], y[val_rows])
        scores = score_model(model, folder, x[val_rows])
        result = {
            "model": name,
            "max_epochs": config["smoke"]["max_epochs"],
            "fit_rows": int(fit_rows.sum()),
            "selection_rows": int(val_rows.sum()),
            "finite_scores": bool(np.isfinite(scores).all()),
            "resources": s3._resources(start),
        }
        write_json(stage / "smoke.json", result)
    return result


def fit(config):
    """Fit every model on 2022-2023, choose its stopping point and threshold on 2024."""
    from importlib.metadata import version

    from pitstop.metrics import select_threshold
    from pitstop.s2_metrics import prediction_rows

    start = time.perf_counter()
    samples, arrays = verified_inputs(config)
    s2_config = yaml.safe_load(
        (ROOT / u3.load_config(config["u3_config"])["s2_config"]).read_text()
    )
    processed = ROOT / config["paths"]["processed"]
    y = samples.y.to_numpy()
    fit_rows, val_rows = (
        samples.block.eq("fit").to_numpy(),
        samples.block.eq("selection").to_numpy(),
    )
    predictions, thresholds = {}, {}
    with s2.publish_dir(ROOT / config["paths"]["runs"] / "frozen") as stage:
        for name in model_names(config):
            folder = stage / name
            folder.mkdir()
            model = resolved_config(config, name)
            write_json(folder / "config.json", model)
            x = arrays[model["input"]]
            fit_model(model, folder, x[fit_rows], y[fit_rows], x[val_rows], y[val_rows])
            scores = score_model(model, folder, x[val_rows])
            threshold, f1 = select_threshold(y[val_rows], scores)
            write_json(
                folder / "threshold.json",
                {"threshold": threshold, "chosen_on": "selection", "selection_f1": f1},
            )
            predictions[name] = prediction_rows(samples.loc[val_rows], scores, "selection")
            predictions[name].to_parquet(folder / "selection.parquet", index=False)
            thresholds[name] = threshold
        result = evaluate(config, predictions, thresholds, s2_config["bootstrap"])
        result["thresholds"] = thresholds
        write_json(stage / "selection.json", result)
        write_json(
            stage / "models.json",
            {
                "inputs_sha256": digest(processed / "inputs.json"),
                "code_commit": _git("rev-parse", "HEAD").stdout.strip(),
                "packages": {
                    name: version(name)
                    for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "torch")
                },
                "models": {
                    name: {
                        "config": read_json(stage / name / "config.json"),
                        "threshold": read_json(stage / name / "threshold.json"),
                        "history": read_json(stage / name / "history.json"),
                    }
                    for name in model_names(config)
                },
                "selection_leakage_audit": result["leakage_audit"],
                "resources": s3._resources(start),
                "payloads": s2._payload_hashes(stage),
            },
        )
    return result["leakage_audit"]


# Freeze -------------------------------------------------------------------------------------


def _tracked_and_committed(path):
    if _git("ls-files", "--error-unmatch", path).returncode != 0:
        raise ValueError(f"Not tracked by Git: {path}")
    if _git("diff", "--quiet", "HEAD", "--", path).returncode != 0:
        raise ValueError(f"Differs from the committed version: {path}")


def freeze(config):
    """Record config, input, scaler, model and threshold hashes before any 2025 score exists."""
    runs = ROOT / config["paths"]["runs"]
    if (runs / "historical").exists() or (runs / TEST).exists():
        raise FileExistsError("N1 was already scored on 2025; the freeze must come first")
    if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ValueError("Freeze needs a clean tracked tree")
    _tracked_and_committed(config["protocol"])
    record = read_json(ROOT / config["paths"]["processed"] / "inputs.json")
    verified_inputs(config)
    frozen = runs / "frozen"
    lock = read_json(frozen / "models.json")
    verify_hashes(frozen, lock["payloads"])
    if lock["selection_leakage_audit"]["required"]:
        raise ValueError("D8 leakage alarm on 2024: audit before any freeze")
    models = {}
    for name in model_names(config):
        family = name.partition("_s")[0]
        files = {f: h for f, h in lock["payloads"].items() if f.startswith(f"{name}/")}
        models[name] = {
            "role": config["models"][family]["role"],
            "model_dir": str((frozen / name).relative_to(ROOT)),
            "threshold": read_json(frozen / name / "threshold.json")["threshold"],
            "threshold_chosen_on": "selection",
            "config": read_json(frozen / name / "config.json"),
            "files_sha256": {f.split("/", 1)[1]: h for f, h in files.items()},
        }
    u3_config = u3.load_config(config["u3_config"])
    test = read_json(ROOT / u3_config["freeze"])["test_block"]
    result = {
        "task": "N1",
        "status": "FROZEN before any 2025 score",
        "frozen_on": datetime.now(UTC).date().isoformat(),
        "code_commit": _git("rev-parse", "HEAD").stdout.strip(),
        "protocol": {"path": config["protocol"], "sha256": digest(ROOT / config["protocol"])},
        "target": "D2 tyre change on lap t+1, Max Verstappen at Red Bull, cutoff T = Time(t)",
        "source_hashes": record["source_hashes"],
        "inputs": {
            "processed_dir": config["paths"]["processed"],
            "inputs_sha256": digest(ROOT / config["paths"]["processed"] / "inputs.json"),
            "payloads": record["payloads"],
            "scaler": record["scaler"],
            "feature_order": record["feature_order"],
            "window": record["window"],
        },
        "models_record": {
            "path": str((frozen / "models.json").relative_to(ROOT)),
            "sha256": digest(frozen / "models.json"),
        },
        "models": models,
        "comparisons": [
            f"{name} minus {right}"
            for name in model_names(config)
            if name.partition("_s")[0] in NETWORKS
            for right in config["comparators"]
        ],
        **_rules(config),
        "seed_rule": "each seed is a candidate with its own stopping epoch and threshold; "
        "outcomes are reported as counts over seeds, seed means are descriptive only",
        "multiplicity": "97.5% intervals as in U1; not family-wise corrected for these comparisons",
        "historical_block": record["blocks"]["historical"]["races"],
        "test_block": {key: test[key] for key in ("source", "source_sha256", "split", "races")},
    }
    path = ROOT / config["freeze"]
    if path.exists():
        raise FileExistsError(f"N1 freeze already written: {path}")
    write_json(path, result)
    return {"freeze": config["freeze"], "sha256": digest(path)}


def freeze_check(config):
    """Recompute every hash in the N1 freeze and the inputs it binds."""
    record = read_json(ROOT / config["freeze"])
    _tracked_and_committed(config["freeze"])
    verify_hashes(ROOT, {record["protocol"]["path"]: record["protocol"]["sha256"]})
    verify_hashes(ROOT, record["source_hashes"])
    processed = ROOT / record["inputs"]["processed_dir"]
    verify_hashes(processed, {"inputs.json": record["inputs"]["inputs_sha256"]})
    verify_hashes(ROOT, {record["models_record"]["path"]: record["models_record"]["sha256"]})
    for name, model in record["models"].items():
        folder = ROOT / model["model_dir"]
        verify_hashes(folder, model["files_sha256"])
        if read_json(folder / "config.json") != resolved_config(config, name):
            raise ValueError(f"Freeze mismatch for the {name} config")
        if read_json(folder / "threshold.json")["threshold"] != model["threshold"]:
            raise ValueError(f"Freeze mismatch for the {name} threshold")
    if list(record["models"]) != model_names(config):
        raise ValueError("N1 config names other models than the freeze")
    return record


# Scoring 2025 -------------------------------------------------------------------------------


def _score_block(config, record, rows, arrays, split, bootstrap, built=None):
    from pitstop.s2_metrics import prediction_rows

    samples = rows[METADATA].reset_index(drop=True)
    samples.insert(0, "row_id", np.arange(len(samples), dtype="int64"))
    predictions, thresholds = {}, {}
    for name, model in record["models"].items():
        scores = score_model(
            model["config"], ROOT / model["model_dir"], arrays[model["config"]["input"]]
        )
        predictions[name] = prediction_rows(samples, scores, split)
        thresholds[name] = model["threshold"]
    return predictions, evaluate(config, predictions, thresholds, bootstrap, built) | {
        "thresholds": thresholds
    }


def historical(config):
    """Score the frozen models once on 2025 rounds 1-12 as descriptive evidence."""
    start = time.perf_counter()
    record = freeze_check(config)
    samples, arrays = verified_inputs(config)
    u3_config = u3.load_config(config["u3_config"])
    s2_config = yaml.safe_load((ROOT / u3_config["s2_config"]).read_text())
    rows = samples.block.eq("historical").to_numpy()
    history = {kind: np.ascontiguousarray(x[rows]) for kind, x in arrays.items()}
    with s2.publish_dir(ROOT / config["paths"]["runs"] / "historical") as stage:
        predictions, result = _score_block(
            config, record, samples.loc[rows], history, "historical", s2_config["bootstrap"]
        )
        for name, frame in predictions.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        result = {
            "block": "historical",
            "freeze_sha256": digest(ROOT / config["freeze"]),
            "code_commit": _git("rev-parse", "HEAD").stdout.strip(),
            "eligibility": read_json(ROOT / config["paths"]["processed"] / "inputs.json")[
                "historical_eligibility"
            ],
            **result,
            "resources": s3._resources(start),
        }
        write_json(stage / "result.json", result)
    return result["leakage_audit"]


def claim_test_run(config, approval):
    """Refuse a second test run, then create the never-removed marker atomically."""
    output = ROOT / config["paths"]["runs"] / TEST
    marker = ROOT / config["paths"]["test_marker"]
    if output.exists() or marker.exists():
        raise FileExistsError("The N1 test block was already started; it runs only once")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x") as file:
        json.dump({"approval": approval, "started_unix": time.time()}, file, indent=2)
    return marker


def test_preconditions(config, approval_path):
    """Every refusal before any test lap, label or model is read."""
    approval = u3.approval_record(approval_path, config["freeze"])
    marker = ROOT / config["paths"]["test_marker"]
    if marker.exists() or (ROOT / config["paths"]["runs"] / TEST).exists():
        raise FileExistsError("The N1 test block was already started; it runs only once")
    return approval


def test(config, approval_path=None):
    """Score 2025 rounds 13-24 once with the frozen models; needs a tracked approval file."""
    start = time.perf_counter()
    approval = test_preconditions(config, approval_path)
    record = freeze_check(config)
    u3_config = u3.load_config(config["u3_config"])
    u2_freeze, s2_config = u3.freeze_check(u3_config)
    races = u3.test_races()
    if races != record["test_block"]["races"]:
        raise ValueError("Test races differ from the N1 freeze")
    marker = claim_test_run(config, approval)
    with s2.publish_dir(ROOT / config["paths"]["runs"] / TEST) as stage:
        built = u3.build_block(s2_config, "locked", races)
        eligibility = built["eligibility"] | {"recorded_before_model_load": True}
        write_json(stage / "eligibility.json", eligibility)
        write_json(marker, read_json(marker) | {"eligibility": eligibility})
        audit = u3.cutoff_audit(built, u3_config["cutoff_audit"])
        rows = built["rows"].reset_index(drop=True)
        x = u3.matrices(rows, u2_freeze, u3_config["candidate"])[config["bundle"]]
        sources = window_sources(rows, config["window"])
        windows = build_windows(x, sources)
        window_check = check_windows(rows, x, sources, windows)
        predictions, result = _score_block(
            config,
            record,
            rows,
            {"tabular": x, "sequences": windows},
            TEST,
            s2_config["bootstrap"],
            built,
        )
        for name, frame in predictions.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        result = {
            "block": TEST,
            "freeze_sha256": digest(ROOT / config["freeze"]),
            "code_commit": _git("rev-parse", "HEAD").stdout.strip(),
            "approval": approval,
            "eligibility": eligibility,
            "cutoff_audit": audit,
            "windows": window_check,
            **result,
            "resources": s3._resources(start),
        }
        write_json(stage / "result.json", result)
    return result["leakage_audit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = ("prepare", "smoke", "fit", "freeze", "historical", "test")
    parser.add_argument("phase", choices=phases)
    parser.add_argument("--approval", help="tracked approval file (test phase only)")
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.phase == TEST:
        print(test(config, args.approval))
        return
    if args.approval is not None:
        raise ValueError("Approval only applies to the test phase")
    actions = {"prepare": prepare, "smoke": smoke, "fit": fit, "freeze": freeze}
    print((actions | {"historical": historical})[args.phase](config))


if __name__ == "__main__":
    main()
