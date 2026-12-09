"""N2b: experiment 2, Stage B. Fine-tune the frozen Stage A networks on Verstappen's rows.

Phases, in order:
- `prepare` writes the fold 1-3 inputs (Stage A inputs rescaled on each fold's pretraining
  rows) and checks that the Stage A inputs and their test-time construction are reproduced;
- `smoke` checks that the fixed-epoch loop reproduces the frozen Stage A weights exactly;
- `folds` pretrains (folds 1-3) and fine-tunes every network seed, scoring each fold's
  validation season after every fine-tuning epoch 0..30;
- `select` chooses the epoch count E and the threshold on the pooled out-of-fold rows;
- `final` fine-tunes each Stage A network on 2022 to 2025 rounds 1-12 for E epochs;
- `freeze` records every hash before any test read;
- `test` scores Stage A and Stage B once on 2025 rounds 13-24, only with a tracked human
  approval bound to both freezes and a single-use marker. `--dry-run` runs the same scoring
  on 2025 rounds 1-12 in a temporary folder, without approval, marker or v1 test files.
"""

import argparse
import json
import os
import random
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from pitstop import n2a
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.n2_data import added_inputs, race_situation
from pitstop.s2_data import digest, verify_hashes
from pitstop.s3 import _resources

CONFIG = "configs/v2/n2b.yaml"
TEST = "test"
CODE_FILES = (
    "src/pitstop/n2b.py",
    "src/pitstop/n1_v1.py",
    "src/pitstop/u3_metrics.py",
    "src/pitstop/s2_metrics.py",
    "src/pitstop/dataset.py",
)


def load_config(path=CONFIG):
    path = ROOT / path
    config = yaml.safe_load(path.read_text()) | {"config_file": str(path.relative_to(ROOT))}
    config["stage_a"] = n2a.load_config(config["n2a_config"])
    return config


def source_hashes(config):
    stage_a = n2a.source_hashes(config["stage_a"])
    files = [
        config["config_file"],
        config["n2a_freeze"],
        config["u2_freeze"],
        config["v1_test_freeze"],
        *CODE_FILES,
    ]
    return stage_a | {file: digest(ROOT / file) for file in files}


def stage_a_record(config):
    """The verified N2a freeze: chosen k, models, thresholds and stopping epochs."""
    record = n2a.freeze_check(config["stage_a"])
    if digest(ROOT / config["n2a_freeze"]) != digest(ROOT / config["stage_a"]["freeze"]):
        raise ValueError("The N2b config names another N2a freeze")
    return record


def best_epoch(model):
    history = read_json(ROOT / model["model_dir"] / "history.json")
    return int(history[-1]["best_epoch"])


# Rows and inputs ----------------------------------------------------------------------------


def blocks(samples):
    """Season block of each row: 2022, 2023, 2024 (v1 train) or 2025 (rounds 1-12, v1 val)."""
    season = samples.race_id.str[:4].astype(str).to_numpy()
    if (season[samples.split.eq("val").to_numpy()] != "2025").any():
        raise ValueError("Validation rows must be 2025 rounds 1-12")
    if set(samples.split) - {"train", "val"} or (season == "2025").sum() != (
        samples.split.eq("val").sum()
    ):
        raise ValueError("Only v1 train and validation rows may enter the folds")
    return season


def fold_rows(config, samples, focal, fold):
    """Boolean masks: all-driver pretraining rows, Verstappen fine-tuning and validation rows."""
    season = blocks(samples)
    held = season == config["folds"][fold]["validate"]
    rows = {"pretrain": ~held, "fine_tune": ~held & focal, "validate": held & focal}
    if (rows["pretrain"] & held).any() or (rows["fine_tune"] & held).any():
        raise ValueError(f"{fold} trains on its validated season")
    return rows


def _scaled_columns(radius):
    """Positions of the scaled inputs in the 17-input order and their names."""
    from pitstop.dataset import SCALED

    names = [*FEATURES, *added_inputs(radius)]
    columns = [*SCALED, *added_inputs(radius)]
    return [names.index(c) for c in columns], columns


def stage_a_scaling(config, radius):
    """Mean and scale of every scaled input as Stage A used them (v1 15 + N2a two)."""
    v1 = read_json(ROOT / config["stage_a"]["v1"]["processed"] / "preprocess.json")["scaling"]
    added = read_json(
        ROOT / config["stage_a"]["paths"]["processed"] / n2a.variant(radius) / "preprocess.json"
    )["scaling"]
    _, columns = _scaled_columns(radius)
    if v1["columns"] + added["columns"] != columns:
        raise ValueError("Unexpected scaled column order")
    return {
        "columns": columns,
        "mean": v1["mean"] + added["mean"],
        "scale": v1["scale"] + added["scale"],
    }


def rescale(arrays, real, old, new, radius):
    """Undo `old` scaling and apply `new` on scaled inputs; padded window steps stay zero."""
    index, _ = _scaled_columns(radius)
    shift = (np.array(old["mean"]) - np.array(new["mean"])) / np.array(new["scale"])
    factor = np.array(old["scale"]) / np.array(new["scale"])
    tabular = arrays["tabular"].astype("float64")
    tabular[:, index] = tabular[:, index] * factor + shift
    sequences = arrays["sequences"].astype("float64")
    steps = sequences[real]
    steps[:, index] = steps[:, index] * factor + shift
    sequences[real] = steps
    return {"tabular": tabular.astype("float32"), "sequences": sequences.astype("float32")}


def fold_scaling(arrays, rows, stage, radius):
    """Mean and scale (ddof 0) of the unscaled inputs on the fold's pretraining sample rows."""
    index, columns = _scaled_columns(radius)
    raw = arrays["tabular"][rows][:, index].astype("float64")
    raw = raw * np.array(stage["scale"]) + np.array(stage["mean"])
    std = raw.std(axis=0)
    return {
        "columns": columns,
        "mean": raw.mean(axis=0).tolist(),
        "scale": np.where(std > 0, std, 1.0).tolist(),
        "ddof": 0,
        "fit_rows": int(rows.sum()),
    }


def append_inputs(samples, arrays, features, radius, scaling):
    """v1 rows plus the two inputs scaled with frozen statistics (the Stage A construction)."""
    added = list(added_inputs(radius))
    on_rows = samples[list(KEY)].merge(features, on=list(KEY), how="left", validate="one_to_one")
    if on_rows[added].isna().any().any():
        raise ValueError("N2 inputs are missing for sample rows")
    tabular = np.hstack([arrays["tabular"], n2a._scaled(on_rows, scaling).to_numpy("float32")])
    v1 = arrays["sequences"]
    n, width, _ = v1.shape
    real = v1[..., -1] == 0
    lookup = pd.MultiIndex.from_frame(features[list(KEY)])
    steps = pd.MultiIndex.from_arrays(
        [
            np.repeat(samples.race_id.to_numpy(), width),
            np.repeat(samples.driver_number.to_numpy(), width),
            n2a.window_laps(samples, width).ravel(),
        ]
    )
    rows = lookup.get_indexer(steps).reshape(n, width)
    if (rows[real] < 0).any():
        raise ValueError("A real v1 window step has no N2 input value")
    extra = np.zeros((n, width, 2), dtype="float32")
    extra[real] = n2a._scaled(features, scaling).to_numpy("float32")[rows[real]]
    sequences = np.concatenate([v1[..., :-1], extra, v1[..., -1:]], axis=2)
    if not np.array_equal(sequences[:, -1, :-1], tabular):
        raise ValueError("A window's last step differs from its tabular row")
    return {"tabular": tabular.astype("float32"), "sequences": sequences}


def focal_mask(config, samples):
    _, roster = n2a.load_field(config["stage_a"])
    return np.asarray(n2a._focal_rows(samples, roster, config["focal_driver"]))


def prepare(config):
    """Fold 1-3 inputs with fold scaling, plus reproduction checks of the Stage A inputs."""
    start = time.perf_counter()
    record = stage_a_record(config)
    radius = record["chosen_radius"]
    samples, arrays = n2a.verified_inputs(config["stage_a"], radius)
    focal = focal_mask(config, samples)
    real = arrays["sequences"][..., -1] == 0
    stage = stage_a_scaling(config, radius)

    # The test-time construction rebuilds the Stage A arrays from v1 rows and raw features.
    v1_samples, v1_arrays = n2a.load_v1(config["stage_a"])
    features = pd.read_parquet(ROOT / config["stage_a"]["paths"]["processed"] / "features.parquet")
    k_scaling = read_json(
        ROOT / config["stage_a"]["paths"]["processed"] / n2a.variant(radius) / "preprocess.json"
    )["scaling"]
    rebuilt = append_inputs(v1_samples, v1_arrays, features, radius, k_scaling)
    if not v1_samples.equals(samples) or not all(
        np.array_equal(rebuilt[kind], arrays[kind]) for kind in arrays
    ):
        raise ValueError("The test-time input construction does not reproduce Stage A")
    # Undoing and reapplying the Stage A scaling returns the Stage A arrays.
    same = rescale(arrays, real, stage, stage, radius)
    roundtrip = max(float(np.abs(same[k] - arrays[k]).max()) for k in arrays)
    if roundtrip > 1e-5:
        raise ValueError(f"Rescaling round trip differs by {roundtrip}")

    folds = {}
    with n2a.publish_dir(ROOT / config["paths"]["processed"]) as stage_dir:
        for fold, spec in config["folds"].items():
            rows = fold_rows(config, samples, focal, fold)
            entry = {
                "validate": spec["validate"],
                "pretrain": spec["pretrain"],
                **{
                    name: {
                        "rows": int(mask.sum()),
                        "positives": int(samples.y.to_numpy()[mask].sum()),
                        "races": int(samples.race_id[mask].nunique()),
                    }
                    for name, mask in rows.items()
                },
            }
            if spec["pretrain"] == "new":
                scaling = fold_scaling(arrays, rows["pretrain"], stage, radius)
                scaled = rescale(arrays, real, stage, scaling, radius)
                folder = stage_dir / fold
                folder.mkdir()
                row_id = samples.row_id.to_numpy()
                for kind, x in scaled.items():
                    np.savez_compressed(folder / f"{kind}.npz", row_id=row_id, X=x)
                write_json(folder / "scaling.json", scaling)
                entry["scaling"] = scaling
            folds[fold] = entry
        result = {
            "producer_commit": n2a._commit(),
            "source_hashes": source_hashes(config),
            "chosen_radius": radius,
            "stage_a_inputs_sha256": record["inputs"]["inputs_sha256"],
            "verstappen_rows": int(focal.sum()),
            "verstappen_positives": int(samples.y.to_numpy()[focal].sum()),
            "verstappen_races": int(samples.race_id[focal].nunique()),
            "folds": folds,
            "checks": {
                "test_time_construction_reproduces_stage_a": True,
                "rescaling_round_trip_max_abs": roundtrip,
                "no_test_rows": True,
                "validated_season_unseen": True,
            },
            "resources": _resources(start),
            "payloads": n2a._payload_hashes(stage_dir),
        }
        write_json(stage_dir / "inputs.json", result)
    return {k: result[k] for k in ("verstappen_rows", "verstappen_positives", "checks")}


def fold_arrays(config, fold, samples, arrays):
    """Stage A arrays for fold 4 and the final model; rescaled arrays for folds 1-3."""
    if config["folds"][fold]["pretrain"] == "stage_a":
        return arrays
    processed = ROOT / config["paths"]["processed"]
    record = read_json(processed / "inputs.json")
    if record["source_hashes"] != source_hashes(config):
        raise ValueError("N2b source files differ from the producer of the fold inputs")
    payloads = {f: h for f, h in record["payloads"].items() if f.startswith(f"{fold}/")}
    verify_hashes(processed, payloads)
    result = {}
    for kind in ("tabular", "sequences"):
        with np.load(processed / fold / f"{kind}.npz", allow_pickle=False) as file:
            if not np.array_equal(file["row_id"], samples.row_id):
                raise ValueError(f"{fold} {kind} rows are not aligned with the samples")
            result[kind] = file["X"]
    return result


# Training -----------------------------------------------------------------------------------


def _seeded(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def run_epochs(module, model, x, y, epochs, learning_rate, after_epoch=None):
    """The v1 training loop (`train.fit_torch`) for a fixed number of epochs, no stopping."""
    import torch

    cfg = model["training"]
    x, y = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y.astype("float32"))
    optimizer = torch.optim.AdamW(
        module.parameters(), lr=learning_rate, weight_decay=cfg["weight_decay"]
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg["pos_weight"]))
    shuffler = torch.Generator().manual_seed(model["seed"])
    for epoch in range(1, epochs + 1):
        module.train()
        for rows in torch.randperm(len(x), generator=shuffler).split(cfg["batch_size"]):
            optimizer.zero_grad()
            loss = loss_fn(module(x[rows]), y[rows])
            loss.backward()
            if cfg["gradient_clip_norm"] is not None:
                torch.nn.utils.clip_grad_norm_(module.parameters(), cfg["gradient_clip_norm"])
            optimizer.step()
        if after_epoch is not None:
            after_epoch(epoch, module)
    return module


def pretrain(model, x, y, epochs):
    """A new all-driver network: Stage A settings, bias at the rows' log-odds, fixed epochs."""
    from pitstop.predict import build_model

    _seeded(model["seed"])
    module = build_model(model, float(y.mean()))
    return run_epochs(module, model, x, y, epochs, model["training"]["learning_rate"])


def load_module(model, path):
    import torch

    from pitstop.predict import build_model

    module = build_model(model)
    module.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return module


def scores(module, x):
    import torch

    from pitstop.train import _scores

    return _scores(module, torch.from_numpy(np.ascontiguousarray(x))).astype("float64")


def fine_tune(config, model, module, x, y, epochs, x_score=None):
    """Continue training on Verstappen's rows at a tenth of the learning rate.

    Returns the module and, when `x_score` is given, scores after each epoch 0..epochs.
    """
    rate = model["training"]["learning_rate"] * config["fine_tuning"]["learning_rate_factor"]
    curve = [] if x_score is None else [scores(module, x_score)]
    _seeded(model["seed"])
    run_epochs(
        module,
        model,
        x,
        y,
        epochs,
        rate,
        None if x_score is None else lambda _, m: curve.append(scores(m, x_score)),
    )
    return module, curve


def _state_equal(left, right):
    import torch

    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def smoke(config):
    """The fixed-epoch loop reproduces the frozen Stage A weights; time one fine-tuning."""
    import torch

    record = stage_a_record(config)
    radius = record["chosen_radius"]
    samples, arrays = n2a.verified_inputs(config["stage_a"], radius)
    y = samples.y.to_numpy()
    train = samples.split.eq("train").to_numpy()
    result = {"reproduce": {}}
    for name in config["smoke"]["reproduce"]:
        start = time.perf_counter()
        frozen = record["models"][name]
        model = frozen["config"]
        x = arrays[model["input"]]
        module = pretrain(model, x[train], y[train], best_epoch(frozen))
        state = torch.load(ROOT / frozen["model_dir"] / "model.pt", weights_only=True)
        result["reproduce"][name] = {
            "epochs": best_epoch(frozen),
            "weights_equal": _state_equal(module.state_dict(), state),
            "resources": _resources(start),
        }
    start = time.perf_counter()
    name = config["smoke"]["fine_tune"]
    frozen = record["models"][name]
    focal = focal_mask(config, samples)
    rows = fold_rows(config, samples, focal, "fold4")
    x = arrays[frozen["config"]["input"]]
    module = load_module(frozen["config"], ROOT / frozen["model_dir"] / "model.pt")
    _, curve = fine_tune(
        config,
        frozen["config"],
        module,
        x[rows["fine_tune"]],
        y[rows["fine_tune"]],
        2,
        x[rows["validate"]],
    )
    result["fine_tune"] = {
        "model": name,
        "epochs": 2,
        "epoch0_equals_stage_a": bool(
            np.array_equal(
                curve[0],
                scores(
                    load_module(frozen["config"], ROOT / frozen["model_dir"] / "model.pt"),
                    x[rows["validate"]],
                ),
            )
        ),
        "resources": _resources(start),
    }
    path = ROOT / config["paths"]["runs"] / "smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    if not all(entry["weights_equal"] for entry in result["reproduce"].values()):
        raise ValueError("The fixed-epoch loop does not reproduce the Stage A weights")
    return result


# Folds ----------------------------------------------------------------------------------------


def folds(config):
    """Pretrain (folds 1-3) and fine-tune every network seed; a finished fold is kept."""
    import torch

    record = stage_a_record(config)
    radius = record["chosen_radius"]
    samples, stage_arrays = n2a.verified_inputs(config["stage_a"], radius)
    focal = focal_mask(config, samples)
    y = samples.y.to_numpy()
    epochs = config["fine_tuning"]["max_epochs"]
    runs = ROOT / config["paths"]["runs"] / "folds"
    for fold in config["folds"]:
        arrays = fold_arrays(config, fold, samples, stage_arrays)
        rows = fold_rows(config, samples, focal, fold)
        for name, frozen in record["models"].items():
            folder = runs / name / fold
            if (folder / "done.json").exists():
                continue
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True)
            start = time.perf_counter()
            model = frozen["config"]
            x = arrays[model["input"]]
            if config["folds"][fold]["pretrain"] == "new":
                pre = rows["pretrain"]
                module = pretrain(model, x[pre], y[pre], best_epoch(frozen))
                torch.save(module.state_dict(), folder / "pretrained.pt")
            else:
                module = load_module(model, ROOT / frozen["model_dir"] / "model.pt")
            tune, check = rows["fine_tune"], rows["validate"]
            _, curve = fine_tune(config, model, module, x[tune], y[tune], epochs, x[check])
            np.savez_compressed(
                folder / "scores.npz",
                row_id=samples.row_id.to_numpy()[check],
                scores=np.stack(curve),
            )
            write_json(
                folder / "done.json",
                {
                    "pretrain_epochs": best_epoch(frozen)
                    if config["folds"][fold]["pretrain"] == "new"
                    else None,
                    "fine_tune_rows": int(tune.sum()),
                    "validate_rows": int(check.sum()),
                    "code_commit": n2a._commit(),
                    "resources": _resources(start),
                },
            )
            print(name, fold, round(time.perf_counter() - start, 1), flush=True)
    return {"fits": len(record["models"]) * len(config["folds"])}


# Selection ------------------------------------------------------------------------------------


def pooled_frames(config, samples, name):
    """Out-of-fold rows of all four folds with a score column per fine-tuning epoch."""
    runs = ROOT / config["paths"]["runs"] / "folds" / name
    parts = []
    for fold in config["folds"]:
        with np.load(runs / fold / "scores.npz", allow_pickle=False) as file:
            row_id, curve = file["row_id"], file["scores"]
        rows = samples.set_index("row_id").loc[row_id].reset_index()
        rows = rows[["row_id", *KEY, "split", "y", "sc", "vsc", "special_tyre_rule"]]
        parts.append((fold, rows, curve))
    return parts


def frame(rows, score):
    return rows.drop(columns="row_id").assign(score=np.asarray(score, dtype="float64"))


def choose(config, parts):
    """E with the highest pooled AP (ties: smaller E), then the pooled lap-F1 threshold."""
    from sklearn.metrics import average_precision_score

    from pitstop.metrics import select_threshold

    y = np.concatenate([rows.y.to_numpy() for _, rows, _ in parts])
    epochs = parts[0][2].shape[0]
    curve = []
    for epoch in range(epochs):
        pooled = np.concatenate([c[epoch] for _, _, c in parts])
        curve.append(float(average_precision_score(y, pooled)))
    best = int(np.argmax(curve))  # argmax keeps the first, i.e. the smaller E, on ties
    pooled = np.concatenate([c[best] for _, _, c in parts])
    threshold, f1 = select_threshold(y, pooled)
    return {"epochs": best, "threshold": threshold, "pooled_f1": f1, "pooled_ap_curve": curve}


def _timing(rows, threshold):
    from pitstop.s2_metrics import alert_timing

    aggregate, _ = alert_timing(rows, threshold)
    keys = ("stops", "alerts", "detected", "timely", "early", "late", "missed", "false_alarms")
    return {k: aggregate[k] for k in (*keys, "false_alarms_per_race")}


def select(config):
    """Choose E and the threshold per network seed; report folds next to Stage A and v1."""
    start = time.perf_counter()
    record = stage_a_record(config)
    samples, _ = n2a.verified_inputs(config["stage_a"], record["chosen_radius"])
    bootstrap = config["bootstrap"]
    stage_a_validation = read_json(ROOT / config["stage_a"]["reports"] / "N2a-validation.json")
    models = {}
    alarms = {}
    for name, frozen in record["models"].items():
        parts = pooled_frames(config, samples, name)
        chosen = choose(config, parts)
        e, threshold = chosen["epochs"], chosen["threshold"]
        pooled_rows = pd.concat([rows for _, rows, _ in parts], ignore_index=True)
        pooled = {
            label: frame(pooled_rows, np.concatenate([c[epoch] for _, _, c in parts]))
            for label, epoch in (("chosen", e), ("epoch0", 0))
        }
        entry = {**chosen, "pooled": {}, "folds": {}}
        for label, rows in pooled.items():
            measured = n2a._measures(rows, threshold, bootstrap)
            entry["pooled"][label] = {
                "summary": n2a._summary(measured["groups"]),
                "timing": _timing(rows, threshold),
                "groups": measured["groups"],
            }
            if measured["leakage_audit"]["required"]:
                alarms[f"{name} pooled {label}"] = measured["leakage_audit"]["evidence"]
        for fold, rows, curve in parts:
            at_e = frame(rows, curve[e])
            measured = n2a._measures(at_e, threshold, bootstrap)
            if measured["leakage_audit"]["required"]:
                alarms[f"{name} {fold}"] = measured["leakage_audit"]["evidence"]
            entry["folds"][fold] = {
                "validate": config["folds"][fold]["validate"],
                "rows": len(rows),
                "changes": int(rows.y.sum()),
                "races": int(rows.race_id.nunique()),
                "ap_epoch0": n2a._summary(
                    n2a._measures(frame(rows, curve[0]), threshold, bootstrap)["groups"]
                )["average_precision"],
                "summary_at_e": n2a._summary(measured["groups"]),
                "timing_at_e": _timing(at_e, threshold),
            }
        # Fold 4 validates 2025 rounds 1-12, where Stage A and v1 have saved Verstappen values.
        fold4 = entry["folds"]["fold4"]
        stage_a = stage_a_validation["summary"][n2a.variant(record["chosen_radius"])][name]
        v1 = stage_a_validation["summary"]["v1"][name]
        fold4["stage_a"] = stage_a["verstappen"]
        fold4["v1"] = v1["verstappen"]
        _, rows4, curve4 = next(part for part in parts if part[0] == "fold4")
        a_rows = frame(rows4, curve4[0])
        if not np.isclose(
            n2a._summary(n2a._measures(a_rows, frozen["threshold"], bootstrap)["groups"])[
                "average_precision"
            ],
            stage_a["verstappen"]["average_precision"],
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(f"Fold 4 epoch 0 differs from the Stage A model: {name}")
        fold4["stage_a_timing"] = _timing(a_rows, frozen["threshold"])
        models[name] = entry
    result = {
        "task": "N2b",
        "stage": "fold selection",
        "code_commit": n2a._commit(),
        "fold_inputs_sha256": digest(ROOT / config["paths"]["processed"] / "inputs.json"),
        "rules": config["selection"],
        "d8_leakage_alarm": {"required": bool(alarms), "triggered": alarms},
        "models": models,
        "resources": _resources(start),
    }
    write_json(ROOT / config["paths"]["runs"] / "selection.json", result)
    return {
        "d8": result["d8_leakage_alarm"]["required"],
        "chosen": {n: (m["epochs"], m["threshold"]) for n, m in models.items()},
    }


# Final models ---------------------------------------------------------------------------------


def final(config):
    """Fine-tune each Stage A network on Verstappen's 2022 to 2025 rounds 1-12 rows for E."""
    import torch

    record = stage_a_record(config)
    samples, arrays = n2a.verified_inputs(config["stage_a"], record["chosen_radius"])
    focal = focal_mask(config, samples)
    y = samples.y.to_numpy()
    selection = read_json(ROOT / config["paths"]["runs"] / "selection.json")
    if selection["d8_leakage_alarm"]["required"]:
        raise ValueError("D8 leak alarm on the folds: audit before the final models")
    with n2a.publish_dir(ROOT / config["paths"]["runs"] / "final") as stage:
        for name, frozen in record["models"].items():
            start = time.perf_counter()
            chosen = selection["models"][name]
            model = frozen["config"]
            x = arrays[model["input"]]
            module = load_module(model, ROOT / frozen["model_dir"] / "model.pt")
            fine_tune(config, model, module, x[focal], y[focal], chosen["epochs"])
            folder = stage / name
            folder.mkdir()
            torch.save(module.state_dict(), folder / "model.pt")
            write_json(folder / "config.json", model)
            write_json(
                folder / "threshold.json",
                {
                    "threshold": chosen["threshold"],
                    "chosen_on": "pooled out-of-fold rows of the four fold models",
                    "fine_tuning_epochs": chosen["epochs"],
                    "fine_tuning_learning_rate": model["training"]["learning_rate"]
                    * config["fine_tuning"]["learning_rate_factor"],
                    "fine_tuning_rows": int(focal.sum()),
                    "resources": _resources(start),
                },
            )
    return {"final_models": len(record["models"])}


# Freeze ---------------------------------------------------------------------------------------


def freeze(config):
    """Hash fold inputs, fold outputs, selection, final models and the test protocol."""
    if n2a._git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ValueError("Freeze needs a clean tracked tree")
    n2a._tracked_and_committed(config["protocol"])
    runs = ROOT / config["paths"]["runs"]
    if (ROOT / config["paths"]["test"]).exists() or (
        ROOT / config["paths"]["test_marker"]
    ).exists():
        raise FileExistsError("The N2 test was already started; the freeze must come first")
    record = stage_a_record(config)
    selection = read_json(runs / "selection.json")
    if selection["d8_leakage_alarm"]["required"]:
        raise ValueError("D8 leak alarm on the folds: audit before any freeze")
    processed = ROOT / config["paths"]["processed"]
    models = {}
    for name, frozen in record["models"].items():
        folder = runs / "final" / name
        if read_json(folder / "config.json") != frozen["config"]:
            raise ValueError(f"{name} config differs from Stage A")
        models[name] = {
            "model_dir": str(folder.relative_to(ROOT)),
            "config": frozen["config"],
            "fine_tuning_epochs": selection["models"][name]["epochs"],
            "threshold": read_json(folder / "threshold.json")["threshold"],
            "threshold_chosen_on": "pooled out-of-fold rows of the four fold models",
            "files_sha256": {
                f: digest(folder / f) for f in ("model.pt", "config.json", "threshold.json")
            },
            "fold_files_sha256": {
                str(p.relative_to(runs)): digest(p)
                for p in sorted((runs / "folds" / name).rglob("*"))
                if p.is_file()
            },
        }
    result = {
        "task": "N2b",
        "status": "FROZEN; the test split was not read",
        "frozen_on": datetime.now(UTC).date().isoformat(),
        "code_commit": n2a._commit(),
        "config": {"path": config["config_file"], "sha256": digest(ROOT / config["config_file"])},
        "protocol": {"path": config["protocol"], "sha256": digest(ROOT / config["protocol"])},
        "n2a_freeze": {"path": config["n2a_freeze"], "sha256": digest(ROOT / config["n2a_freeze"])},
        "chosen_radius": record["chosen_radius"],
        "source_hashes": source_hashes(config),
        "fold_inputs": {
            "processed_dir": config["paths"]["processed"],
            "inputs_sha256": digest(processed / "inputs.json"),
        },
        "selection": {
            "path": str((runs / "selection.json").relative_to(ROOT)),
            "sha256": digest(runs / "selection.json"),
        },
        "models": models,
    }
    path = ROOT / config["freeze"]
    if path.exists():
        raise FileExistsError(f"N2b freeze already written: {path}")
    write_json(path, result)
    return {"freeze": config["freeze"], "sha256": digest(path)}


def freeze_check(config):
    """Recompute every hash the N2b freeze binds (and the N2a freeze through Stage A)."""
    record = read_json(ROOT / config["freeze"])
    n2a._tracked_and_committed(config["freeze"])
    stage_a_record(config)
    verify_hashes(ROOT, record["source_hashes"])
    for key in ("config", "protocol", "n2a_freeze", "selection"):
        verify_hashes(ROOT, {record[key]["path"]: record[key]["sha256"]})
    processed = ROOT / record["fold_inputs"]["processed_dir"]
    verify_hashes(processed, {"inputs.json": record["fold_inputs"]["inputs_sha256"]})
    runs = ROOT / config["paths"]["runs"]
    for model in record["models"].values():
        verify_hashes(ROOT / model["model_dir"], model["files_sha256"])
        verify_hashes(runs, model["fold_files_sha256"])
    return record


# Test -----------------------------------------------------------------------------------------


def approval_record(config, path):
    """A tracked, committed human approval bound to both the N2a and the N2b freeze."""
    if path is None:
        raise ValueError("The test needs --approval with a tracked human approval file")
    relative = str(Path(path))
    n2a._tracked_and_committed(relative)
    record = read_json(ROOT / relative)
    reference = record.get("reference")
    if record.get("block") != TEST or not isinstance(reference, str) or not reference.strip():
        raise ValueError("Approval needs block 'test' and a non-empty human reference")
    if record.get("n2a_freeze_sha256") != digest(ROOT / config["n2a_freeze"]):
        raise ValueError("Approval is bound to a different N2a freeze")
    if record.get("n2b_freeze_sha256") != digest(ROOT / config["freeze"]):
        raise ValueError("Approval is bound to a different N2b freeze")
    return {"file": relative, "sha256": digest(ROOT / relative), **record}


def claim_test_run(config, approval):
    """Refuse a second run, then create the never-removed marker atomically."""
    marker = ROOT / config["paths"]["test_marker"]
    if marker.exists() or (ROOT / config["paths"]["test"]).exists():
        raise FileExistsError("The N2 test was already started; it runs only once")
    marker.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(handle, "w") as file:
        json.dump({"approval": approval, "started_unix": time.time()}, file, indent=2)
    return marker


def block_inputs(config, split, radius, scaling):
    """v1 rows of one split plus the two inputs computed from that split's races."""
    stage_a = config["stage_a"] | {"splits": [split]}
    samples, arrays = n2a.load_v1(stage_a)
    laps, roster = n2a.load_field(stage_a)
    pairs = samples[["race_id", "driver_number"]].drop_duplicates()
    features = race_situation(laps, roster, pairs, (radius,))
    focal = np.asarray(n2a._focal_rows(samples, roster, config["focal_driver"]))
    return samples, append_inputs(samples, arrays, features, radius, scaling), focal


def _v1_saved(config, names):
    """v1 frozen network runs by split, hash-checked against the v1 test freeze (dry run)."""
    from pitstop.n1_v1 import FROZEN_FILES

    freeze_runs = read_json(ROOT / config["v1_test_freeze"])["runs"]
    result = {}
    for run_id, hashes in freeze_runs.items():
        _, family, seed, _ = run_id.split("_")
        name = f"{family}_{seed}"
        if name not in names:
            continue
        folder = ROOT / "runs" / run_id
        verify_hashes(folder, {f: hashes[f] for f in FROZEN_FILES})
        result[name] = folder
    return result


def v1_frame(folder, rows, split):
    predictions = pd.read_parquet(folder / "predictions.parquet", filters=[("split", "==", split)])
    merged = rows.drop(columns="score").merge(
        predictions[[*KEY, "y", "score"]],
        on=list(KEY),
        how="left",
        suffixes=("", "_v1"),
        validate="one_to_one",
    )
    if merged.score.isna().any() or (merged.y != merged.y_v1).any():
        raise ValueError("v1 predictions differ from the N2 keys or labels")
    return merged.drop(columns="y_v1")


def compare(config, frames, thresholds, leakage):
    """Verstappen: U1 timely-rate comparisons; all drivers: Stage A minus v1 AP at 95%."""
    from pitstop.metrics import paired_bootstrap
    from pitstop.u3_metrics import (
        false_alarms_per_race,
        outcome,
        paired_timely_bootstrap,
        race_timing,
    )

    u2 = read_json(ROOT / config["u2_freeze"])
    rules = {key: u2[key] for key in ("primary_measure", "interval", "bootstrap")}
    limit = rules["primary_measure"]["false_alarm_limit_per_eligible_race"]
    bootstrap = config["bootstrap"]
    verstappen, all_drivers = {}, {}
    for name in thresholds["stage_b"]:
        for left, right in (("stage_b", "v1"), ("stage_a", "v1"), ("stage_b", "stage_a")):
            a = frames[left]["verstappen"][name]
            b = frames[right]["verstappen"][name]
            ta, tb = thresholds[left][name], thresholds[right][name]
            paired = paired_timely_bootstrap(
                a,
                b,
                ta,
                tb,
                draws=rules["bootstrap"]["draws"],
                seed=rules["bootstrap"]["seed"],
                level=rules["interval"]["level"],
            )
            alarms = false_alarms_per_race(race_timing(a, ta)[1])
            verstappen[f"{name} {left} minus {right}"] = {
                "timely_rate": paired,
                "candidate_false_alarms_per_race": alarms,
                "outcome": outcome(paired, alarms, limit, leakage),
                "secondary_95": paired_bootstrap(
                    a, b, ta, tb, bootstrap_samples=bootstrap["samples"], seed=bootstrap["seed"]
                ),
            }
        all_drivers[f"{name} stage_a minus v1"] = paired_bootstrap(
            frames["stage_a"]["all_drivers"][name],
            frames["v1"]["all_drivers"][name],
            thresholds["stage_a"][name],
            thresholds["v1"][name],
            bootstrap_samples=bootstrap["samples"],
            seed=bootstrap["seed"],
        )
    return rules, verstappen, all_drivers


def score_block(config, split, output, v1_folders):
    """Score Stage A (all drivers) and Stage B (Verstappen) on one split and compare with v1."""
    start = time.perf_counter()
    a_record = stage_a_record(config)
    b_record = read_json(ROOT / config["freeze"])
    radius = a_record["chosen_radius"]
    scaling = read_json(
        ROOT / config["stage_a"]["paths"]["processed"] / n2a.variant(radius) / "preprocess.json"
    )["scaling"]
    if scaling != a_record["scaler"]["scaling"]:
        raise ValueError("The Stage A scaler differs from the N2a freeze")
    samples, arrays, focal = block_inputs(config, split, radius, scaling)
    base = samples[[*KEY, "split", "y", "sc", "vsc", "special_tyre_rule"]].reset_index(drop=True)
    frames = {
        stage: {"all_drivers": {}, "verstappen": {}} for stage in ("stage_a", "stage_b", "v1")
    }
    thresholds = {"stage_a": {}, "stage_b": {}, "v1": {}}
    for name, model in a_record["models"].items():
        x = arrays[model["config"]["input"]]
        a = base.assign(
            score=scores(load_module(model["config"], ROOT / model["model_dir"] / "model.pt"), x)
        )
        frames["stage_a"]["all_drivers"][name] = a
        frames["stage_a"]["verstappen"][name] = a.loc[focal].reset_index(drop=True)
        thresholds["stage_a"][name] = model["threshold"]
        final_model = b_record["models"][name]
        b = (
            base.loc[focal]
            .reset_index(drop=True)
            .assign(
                score=scores(
                    load_module(
                        final_model["config"], ROOT / final_model["model_dir"] / "model.pt"
                    ),
                    x[focal],
                )
            )
        )
        frames["stage_b"]["verstappen"][name] = b
        thresholds["stage_b"][name] = final_model["threshold"]
        v1 = v1_frame(v1_folders[name], a, split)
        frames["v1"]["all_drivers"][name] = v1
        frames["v1"]["verstappen"][name] = v1.loc[focal].reset_index(drop=True)
        thresholds["v1"][name] = read_json(v1_folders[name] / "threshold.json")["threshold"]
    bootstrap = config["bootstrap"]
    measures, alarms = {}, {}
    for stage, scopes in frames.items():
        for scope, by_name in scopes.items():
            for name, rows in by_name.items():
                measured = n2a._measures(rows, thresholds[stage][name], bootstrap)
                key = f"{stage} {scope} {name}"
                measures[key] = {
                    "summary": n2a._summary(measured["groups"]),
                    "timing": _timing(rows, thresholds[stage][name]),
                    "groups": measured["groups"],
                }
                if stage != "v1" and measured["leakage_audit"]["required"]:
                    alarms[key] = measured["leakage_audit"]["evidence"]
    rules, verstappen, all_drivers = compare(config, frames, thresholds, bool(alarms))
    for stage, scopes in frames.items():
        for scope, by_name in scopes.items():
            for name, rows in by_name.items():
                rows.to_parquet(output / f"{stage}-{scope}-{name}.parquet", index=False)
    result = {
        "split": split,
        "races": sorted(samples.race_id.unique()),
        "rows": {"all_drivers": len(samples), "verstappen": int(focal.sum())},
        "changes": {"all_drivers": int(samples.y.sum()), "verstappen": int(samples.y[focal].sum())},
        "verstappen_races": int(samples.race_id[focal].nunique()),
        "n2a_freeze_sha256": digest(ROOT / config["n2a_freeze"]),
        "n2b_freeze_sha256": digest(ROOT / config["freeze"]),
        "code_commit": n2a._commit(),
        "thresholds": thresholds,
        "d8_leakage_alarm": {"required": bool(alarms), "triggered": alarms},
        "rules": rules,
        "verstappen_comparisons": verstappen,
        "all_driver_comparisons": all_drivers,
        "measures": measures,
        "resources": _resources(start),
    }
    write_json(output / "result.json", result)
    return result


def test(config, approval_path=None):
    """Score 2025 rounds 13-24 once; needs a tracked approval bound to both freezes."""
    from pitstop import n1_v1

    approval = approval_record(config, approval_path)
    if (ROOT / config["paths"]["test_marker"]).exists() or (
        ROOT / config["paths"]["test"]
    ).exists():
        raise FileExistsError("The N2 test was already started; it runs only once")
    freeze_check(config)
    claim_test_run(config, approval)
    folders = n1_v1.v1_runs(config["v1_test_freeze"])  # checks hashes and v1 test AP
    with n2a.publish_dir(ROOT / config["paths"]["test"]) as stage:
        result = score_block(config, TEST, stage, folders)
        write_json(stage / "approval.json", approval)
    return result["d8_leakage_alarm"]


def dry_run(config):
    """The test scoring on 2025 rounds 1-12 in a temporary folder: no approval, no marker."""
    freeze_check(config)
    names = list(read_json(ROOT / config["freeze"])["models"])
    folders = _v1_saved(config, names)
    with TemporaryDirectory() as temp:
        result = score_block(config, "val", Path(temp), folders)
    summary = {
        "split": result["split"],
        "rows": result["rows"],
        "changes": result["changes"],
        "verstappen_races": result["verstappen_races"],
        "comparisons": len(result["verstappen_comparisons"])
        + len(result["all_driver_comparisons"]),
        "resources": result["resources"],
        "note": "mechanics check only: Stage B trained on these rows, so values mean nothing",
    }
    write_json(ROOT / config["paths"]["runs"] / "dry-run.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "smoke": smoke, "folds": folds, "select": select}
    actions |= {"final": final, "freeze": freeze, "freeze-check": freeze_check}
    actions |= {"dry-run": dry_run, TEST: test}
    parser.add_argument("phase", choices=actions)
    parser.add_argument("--approval", help="tracked approval file (test phase only)")
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.phase == TEST:
        print(test(config, args.approval))
        return
    if args.approval is not None:
        raise ValueError("Approval only applies to the test phase")
    result = actions[args.phase](config)
    print(result if args.phase != "freeze-check" else "N2b freeze verified")


if __name__ == "__main__":
    main()
