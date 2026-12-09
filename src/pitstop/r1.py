"""R1: the protocol of Sasikumar et al. (2025) added one element at a time on our v1 split.

Arms (each adds one element to the previous one; see configs/v2/r1.yaml):
- R0 experiment 1's frozen GRU on our target (lap t+1), scored from its saved test predictions;
- R1 the paper target (lap t is the in-lap), v1 GRU and v1 training;
- R2 random stratified validation windows, SMOTE 1.0 and class weights 1:3;
- R3 the paper Bi-LSTM (W = 10) with the paper optimizer settings;
- R1L and R3L: R1 and R3 plus the raw lap time of lap t and its change from lap t-1;
- R4 as R3L, but the test is a random 20% of all 2022-2025 windows (same races as training).

Phases, in order:
- `fit --arm R1|R1L|R2|R3|R3L --seed S` trains on 2022-2024; threshold on validation;
- `validate` summarises the pre-gate arms on validation and both targets;
- `freeze` records every hash; nothing of 2025 rounds 13-24 has been read before it;
- `dry-run` runs the scoring code on 2025 rounds 1-12 in a temporary folder (mechanics only);
- `fit-r4 --seed S --approval FILE` and `score --approval FILE` run only with a tracked human
  approval bound to the freeze; `score` claims a single-use marker and scores R0-R4 once.
"""

import argparse
import copy
import json
import os
import random
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from torch import nn

from pitstop import n2a
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.metrics import select_threshold
from pitstop.s2_data import digest, verify_hashes

CONFIG = "configs/v2/r1.yaml"
PRE_GATE = ("R1", "R1L", "R2", "R3", "R3L")
CODE_FILES = (
    "src/pitstop/r1.py",
    "src/pitstop/n2a.py",
    "src/pitstop/n1_v1.py",
    "src/pitstop/train.py",
    "src/pitstop/predict.py",
    "src/pitstop/metrics.py",
    "src/pitstop/models/rnn.py",
    "uv.lock",
)
MODEL_FILES = ("config.json", "model.pt", "history.json", "threshold.json", "validation.parquet")
LAP_FILE = "lap_inputs.json"
LAP_TIME = FEATURES.index("lap_time_rel")


def load_config(path=CONFIG):
    path = ROOT / path
    return yaml.safe_load(path.read_text()) | {"config_file": str(path.relative_to(ROOT))}


# Data ----------------------------------------------------------------------------------------


def load_block(config, splits):
    """v1 samples and windows of the named splits only (other splits are never loaded)."""
    samples, arrays = n2a.load_v1({"v1": config["v1"], "splits": list(splits)})
    return samples, arrays["sequences"]


def paper_target(samples):
    """Paper `HasPitStop`: row t is positive when our label of lap t-1 is (lap t is the in-lap).

    Looked up by exact key, so a missing lap t-1 row drops row t. Returns (keep mask, labels).
    """
    previous = samples[list(KEY)].assign(
        lap_number=samples.lap_number + 1, y_previous=samples.y.to_numpy()
    )
    merged = samples[list(KEY)].merge(previous, on=list(KEY), how="left", validate="one_to_one")
    keep = merged.y_previous.notna().to_numpy()
    return keep, merged.y_previous.to_numpy()[keep].astype("int8")


def unscaled_lap_time(config, x):
    """lap_time_rel of each window's last step (lap t) before standardisation."""
    scaling = read_json(ROOT / config["v1"]["processed"] / "preprocess.json")["scaling"]
    column = scaling["columns"].index("lap_time_rel")
    return x[:, -1, LAP_TIME] * scaling["scale"][column] + scaling["mean"][column]


def target_stats(config, samples, x):
    """Positive rate and mean lap_time_rel of positive and negative rows for both targets."""
    lap_time = unscaled_lap_time(config, x)
    keep, y_paper = paper_target(samples)
    result = {}
    for name, y, times in (
        ("ours_next_lap", samples.y.to_numpy(), lap_time),
        ("paper_in_lap", y_paper, lap_time[keep]),
    ):
        result[name] = {
            "rows": len(y),
            "positives": int(y.sum()),
            "positive_rate": float(y.mean()),
            "mean_lap_time_rel_positive": float(times[y == 1].mean()),
            "mean_lap_time_rel_negative": float(times[y == 0].mean()),
        }
    result["rows_dropped_without_lap_t_minus_1"] = int((~keep).sum())
    return result


def raw_lap_times(config, races):
    """Raw lap time of each real lap in seconds and its change from lap t-1 (no masking)."""
    laps = pd.read_parquet(
        ROOT / config["v1"]["raw"] / "laps.parquet",
        columns=["race_id", "DriverNumber", "LapNumber", "LapTime", "FastF1Generated"],
        filters=[("race_id", "in", list(races))],
    )
    laps = laps.loc[~laps.FastF1Generated].rename(
        columns={"DriverNumber": "driver_number", "LapNumber": "lap_number"}
    )
    table = laps[list(KEY)].assign(lap_time_s=laps.LapTime.to_numpy("float64"))
    previous = table.assign(lap_number=table.lap_number + 1).rename(
        columns={"lap_time_s": "previous_s"}
    )
    table = table.merge(previous, on=list(KEY), how="left", validate="one_to_one")
    return table.assign(delta_lap_time_s=table.lap_time_s - table.previous_s)


def lap_time_windows(config, samples, x):
    """Raw lap inputs at every window step (NaN where unknown) and the real-step mask."""
    table = raw_lap_times(config, sorted(samples.race_id.unique()))
    n, width, _ = x.shape
    steps = pd.MultiIndex.from_arrays(
        [
            np.repeat(samples.race_id.to_numpy(), width),
            np.repeat(samples.driver_number.to_numpy(), width),
            n2a.window_laps(samples, width).ravel(),
        ]
    )
    rows = pd.MultiIndex.from_frame(table[list(KEY)]).get_indexer(steps).reshape(n, width)
    values = np.full((n, width, len(config["lap_inputs"])), np.nan)
    found = rows >= 0
    values[found] = table[config["lap_inputs"]].to_numpy("float64")[rows[found]]
    return values, x[..., -1] == 0


def with_lap_inputs(config, samples, x, stats=None, fit_rows=None):
    """Insert the two raw lap inputs before the padding flag.

    Without `stats`, the fill medians, mean and scale come from lap t of the `fit_rows`
    (the arm's real training rows). Padded steps stay zero.
    """
    values, real = lap_time_windows(config, samples, x)
    if stats is None:
        last = values[fit_rows, -1]
        median = np.nanmedian(last, axis=0)
        filled = np.where(np.isnan(last), median, last)
        std = filled.std(axis=0)
        stats = {
            "columns": list(config["lap_inputs"]),
            "fill_median": median.tolist(),
            "mean": filled.mean(axis=0).tolist(),
            "scale": np.where(std > 0, std, 1.0).tolist(),
            "ddof": 0,
            "fit_rows": int(fit_rows.sum()),
            "missing_on_fit_rows": np.isnan(last).sum(axis=0).tolist(),
        }
    filled = np.where(np.isnan(values), np.array(stats["fill_median"]), values)
    scaled = (filled - np.array(stats["mean"])) / np.array(stats["scale"])
    scaled[~real] = 0
    joined = np.concatenate([x[..., :-1], scaled.astype(x.dtype), x[..., -1:]], axis=2)
    return joined, stats


def stratified_holdout(y, fraction, rng):
    """Boolean mask of a stratified random `fraction` of the rows."""
    held = np.zeros(len(y), dtype=bool)
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        held[rng.choice(rows, size=round(fraction * len(rows)), replace=False)] = True
    return held


def smote(x, y, k, ratio, rng):
    """SMOTE on flattened windows: new minority windows between a window and a minority neighbour.

    Brings the minority count to `ratio` times the majority count. The padding flags of each
    synthetic window are copied from its source window, and its padded steps stay zero.
    One-hot channels become fractional, as in standard SMOTE.
    """
    minority = np.flatnonzero(y == 1)
    count = int(round(ratio * (y == 0).sum())) - len(minority)
    if count <= 0:
        return x, y
    flat = x[minority].reshape(len(minority), -1).astype("float64")
    _, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(flat).kneighbors(flat)
    neighbours = neighbours[:, 1:]  # drop the window itself
    source = rng.integers(len(minority), size=count)
    partner = neighbours[source, rng.integers(k, size=count)]
    gap = rng.random(count)[:, None]
    new = (flat[source] + gap * (flat[partner] - flat[source])).reshape(count, *x.shape[1:])
    pad = x[minority[source], :, -1]
    new[..., -1] = pad
    new[pad == 1, :-1] = 0
    return (
        np.concatenate([x, new.astype(x.dtype)]),
        np.concatenate([y, np.ones(count, dtype=y.dtype)]),
    )


def last_steps(x, window):
    """The last `window` steps of each v1 window (lap t is the last step and always real)."""
    x = np.ascontiguousarray(x[:, -window:])
    if (x[:, -1, -1] != 0).any():
        raise ValueError("The last window step must be a real lap")
    return x


def arm_data(config, arm, seed, samples, x):
    """Training and validation windows of a pre-gate arm from v1 train and validation rows."""
    spec = config["arms"][arm]
    if set(samples.split) - {"train", "val"}:
        raise ValueError("Pre-gate arms read only v1 train and validation rows")
    keep, y = paper_target(samples)
    samples, x = samples[keep].reset_index(drop=True), x[keep]
    train = samples.split.eq("train").to_numpy()
    rng = np.random.default_rng(seed)
    if spec["validation"] == "chronological":
        val = ~train
    else:
        val = np.zeros(len(y), dtype=bool)
        val[np.flatnonzero(train)] = stratified_holdout(
            y[train], config["random_validation"]["fraction"], rng
        )
        train = train & ~val
    info = {}
    if spec["lap_time"]:
        x, info["lap_inputs"] = with_lap_inputs(config, samples, x, fit_rows=train)
    if spec["model"] == "bilstm":
        x = last_steps(x, config["bilstm"]["window"])
    x_train, y_train = x[train], y[train]
    info |= {"real_train_windows": len(y_train), "real_train_positives": int(y_train.sum())}
    if spec["smote"]:
        x_train, y_train = smote(
            x_train,
            y_train,
            config["smote"]["k_neighbors"],
            config["smote"]["sampling_strategy"],
            rng,
        )
    keys = samples.loc[val, [*KEY, "split"]].reset_index(drop=True)
    return x_train, y_train, x[val], y[val], keys, info


# Models --------------------------------------------------------------------------------------


class BiLSTM(nn.Module):
    """Paper Table 1: stacked Bi-LSTM 256 -> 128 -> 64, dropout after each, sigmoid head."""

    def __init__(self, input_size, hidden, dropout):
        super().__init__()
        sizes = [input_size, *[2 * h for h in hidden[:-1]]]
        self.layers = nn.ModuleList(
            nn.LSTM(size, h, batch_first=True, bidirectional=True)
            for size, h in zip(sizes, hidden, strict=True)
        )
        self.dropouts = nn.ModuleList(nn.Dropout(p) for p in dropout)
        self.out = nn.Linear(2 * hidden[-1], 1)

    def forward(self, x):
        for layer, dropout in zip(self.layers[:-1], self.dropouts[:-1], strict=True):
            x = dropout(layer(x)[0])
        _, (state, _) = self.layers[-1](x)
        last = torch.cat([state[0], state[1]], dim=1)  # forward and backward final states
        return self.out(self.dropouts[-1](last)).squeeze(-1)


def model_config(config, arm, seed, input_size):
    spec = config["arms"][arm]
    weight = config["class_weights"]["1"] / config["class_weights"]["0"] if spec["smote"] else 1.0
    if spec["model"] == "bilstm":
        return {"model": "bilstm", "seed": seed, "input_size": input_size, "pos_weight": weight}
    gru = yaml.safe_load((ROOT / config["v1"]["gru"]).read_text())
    model = {key: value for key, value in gru.items() if key not in ("data", "output_dir")}
    model["training"] = model["training"] | {"pos_weight": weight}
    model["architecture"] = model["architecture"] | {"input_size": input_size}
    return model | {"seed": seed}


def input_size(config, arm):
    """v1 channels (15 inputs and the padding flag) plus the raw lap inputs of the arm."""
    return len(FEATURES) + 1 + len(config["lap_inputs"]) * config["arms"][arm]["lap_time"]


def _seeded(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def _probabilities(module, x, batch=4096):
    module.eval()
    with torch.no_grad():
        chunks = [module(torch.from_numpy(x[i : i + batch])) for i in range(0, len(x), batch)]
    return torch.sigmoid(torch.cat(chunks)).numpy().astype("float64")


def fit_bilstm(config, model, x_train, y_train, x_val, y_val):
    """Adam, batch 32, early stopping and ReduceLROnPlateau on unweighted validation loss."""
    cfg = config["bilstm"]
    _seeded(model["seed"], config["torch_threads"])
    module = BiLSTM(model["input_size"], cfg["hidden"], cfg["dropout"])
    optimizer = torch.optim.Adam(module.parameters(), lr=cfg["learning_rate"])
    plateau = cfg["reduce_lr_on_plateau"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=plateau["factor"], patience=plateau["patience"], min_lr=plateau["min_lr"]
    )
    train_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(model["pos_weight"]))
    x_train, y_train = torch.from_numpy(x_train), torch.from_numpy(y_train.astype("float32"))
    y_val_t = torch.from_numpy(y_val.astype("float64"))
    shuffler = torch.Generator().manual_seed(model["seed"])
    history, best_loss, best_epoch, best_state = [], np.inf, 0, None
    for epoch in range(1, cfg["max_epochs"] + 1):
        start = time.perf_counter()
        module.train()
        total = 0.0
        for rows in torch.randperm(len(x_train), generator=shuffler).split(cfg["batch_size"]):
            optimizer.zero_grad()
            loss = train_loss(module(x_train[rows]), y_train[rows])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        p = torch.from_numpy(_probabilities(module, x_val)).clamp(1e-7, 1 - 1e-7)
        val_loss = float(nn.functional.binary_cross_entropy(p, y_val_t))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(x_train),
                "val_loss": val_loss,
                "val_average_precision": float(average_precision_score(y_val, p.numpy())),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - start,
            }
        )
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(module.state_dict())
        elif epoch - best_epoch >= cfg["early_stopping"]["patience"]:
            break
    history.append({"best_epoch": best_epoch})
    return best_state, history


def build(config, model):
    if model["model"] == "bilstm":
        return BiLSTM(model["input_size"], config["bilstm"]["hidden"], config["bilstm"]["dropout"])
    from pitstop.predict import build_model

    return build_model(model)


def score(config, folder, x):
    model = read_json(folder / "config.json")
    module = build(config, model)
    module.load_state_dict(torch.load(folder / "model.pt", weights_only=True, map_location="cpu"))
    return _probabilities(module, x)


def train_and_save(config, model, folder, x_train, y_train, x_val, y_val, keys, extra):
    """Fit, choose the threshold on the validation rows and write a complete fit folder."""
    if folder.exists():
        raise FileExistsError(f"Fit already exists: {folder}")
    start = time.perf_counter()
    lap_inputs = extra.pop("lap_inputs", None)
    if model["model"] == "bilstm":
        state, history = fit_bilstm(config, model, x_train, y_train, x_val, y_val)
    else:
        from pitstop.train import fit_torch

        torch.set_num_threads(config["torch_threads"])
        state, history = fit_torch(model, x_train, y_train, x_val, y_val)
    folder.mkdir(parents=True)
    torch.save(state, folder / "model.pt")
    write_json(folder / "config.json", model)
    write_json(folder / "history.json", history)
    if lap_inputs is not None:
        write_json(folder / LAP_FILE, lap_inputs)
    scores = score(config, folder, x_val)
    threshold, val_f1 = select_threshold(y_val, scores)
    write_json(folder / "threshold.json", {"threshold": threshold, "validation_f1": val_f1})
    keys.assign(y=y_val, score=scores).to_parquet(folder / "validation.parquet", index=False)
    meta = {
        "train_windows": len(y_train),
        "train_positives": int(y_train.sum()),
        "validation_windows": len(y_val),
        "validation_positives": int(y_val.sum()),
        "fit_seconds": time.perf_counter() - start,
        "torch_threads": config["torch_threads"],
    }
    write_json(folder / "meta.json", meta | extra)
    return meta


def fit_folder(config, arm, seed):
    return ROOT / config["paths"]["runs"] / "fits" / arm / f"s{seed}"


def fit(config, arm, seed):
    """Fit one pre-gate arm and seed on v1 train rows; threshold on its validation rows."""
    if arm not in PRE_GATE:
        raise ValueError(f"{arm} is not a pre-gate arm")
    samples, x = load_block(config, ("train", "val"))
    x_train, y_train, x_val, y_val, keys, info = arm_data(config, arm, seed, samples, x)
    model = model_config(config, arm, seed, input_size(config, arm))
    folder = fit_folder(config, arm, seed)
    data = (x_train, y_train, x_val, y_val, keys)
    return train_and_save(config, model, folder, *data, info | {"arm": arm})


# Metrics -------------------------------------------------------------------------------------


def measures(y, scores, threshold):
    """Precision, recall and F1 at the threshold, ROC-AUC, AUC-PR (paper) and AP (ours)."""
    y, scores = np.asarray(y), np.asarray(scores)
    alarms = scores >= threshold
    tp, n_alarms, positives = int((alarms & (y == 1)).sum()), int(alarms.sum()), int(y.sum())
    precision = tp / n_alarms if n_alarms else None
    recall = tp / positives if positives else None
    f1 = 2 * tp / (n_alarms + positives) if n_alarms + positives else None
    both = 0 < positives < len(y)
    if both:
        curve_precision, curve_recall, _ = precision_recall_curve(y, scores)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "auc_pr": float(auc(curve_recall, curve_precision)) if both else None,
        "average_precision": float(average_precision_score(y, scores)) if both else None,
    }


def bootstrap(frame, threshold, unit, samples, seed):
    """Percentile 95% intervals, resampling races (`unit` = 'race') or rows ('row')."""
    y, scores = frame.y.to_numpy(), frame.score.to_numpy()
    if unit == "race":
        groups = list(frame.groupby("race_id", sort=True).indices.values())
    else:
        groups = None
    n = len(groups) if groups is not None else len(y)
    draws = np.random.default_rng(seed).integers(n, size=(samples, n))
    values = {}
    for draw in draws:
        rows = np.concatenate([groups[i] for i in draw]) if groups is not None else draw
        for name, value in measures(y[rows], scores[rows], threshold).items():
            if value is not None:
                values.setdefault(name, []).append(value)
    return {
        "unit": unit,
        "samples": samples,
        "seed": seed,
        "intervals": {
            name: dict(zip(("lower", "upper"), np.percentile(v, [2.5, 97.5]).tolist(), strict=True))
            for name, v in values.items()
        },
        "undefined_draws": {name: samples - len(v) for name, v in values.items()},
    }


def seed_means(per_seed):
    names = ("precision", "recall", "f1", "roc_auc", "auc_pr", "average_precision")
    return {
        name: float(np.mean([s["point"][name] for s in per_seed.values()]))
        for name in names
        if all(s["point"][name] is not None for s in per_seed.values())
    }


def step_table(means, steps):
    """Change of the seed-mean F1, AUC-PR and AP over each configured step between arms."""
    return [
        {
            "from": a,
            "to": b,
            **{
                f"{name}_change": means[b][name] - means[a][name]
                for name in ("f1", "auc_pr", "average_precision")
            },
        }
        for a, b in steps
        if a in means and b in means
    ]


# Validation summary and freeze ---------------------------------------------------------------


def validate(config):
    """R1-R3 on their validation rows and both targets on v1 train and validation rows."""
    samples, x = load_block(config, ("train", "val"))
    targets = {
        split: target_stats(config, samples[rows].reset_index(drop=True), x[rows])
        for split in ("train", "val")
        for rows in [samples.split.eq(split).to_numpy()]
    }
    arms = {}
    for arm in PRE_GATE:
        per_seed = {}
        for seed in config["seeds"]:
            folder = fit_folder(config, arm, seed)
            rows = pd.read_parquet(folder / "validation.parquet")
            threshold = read_json(folder / "threshold.json")["threshold"]
            per_seed[f"s{seed}"] = {
                "threshold": threshold,
                "rows": len(rows),
                "positives": int(rows.y.sum()),
                "point": measures(rows.y, rows.score, threshold),
                "meta": read_json(folder / "meta.json"),
                "best_epoch": read_json(folder / "history.json")[-1]["best_epoch"],
            }
        arms[arm] = {"per_seed": per_seed, "seed_means": seed_means(per_seed)}
    result = {
        "note": "Validation: 2025 rounds 1-12 for R1 and R1L; random 2022-2024 windows for "
        "R2, R3 and R3L. Values are on different rows, so steps across that line mix effects.",
        "targets": targets,
        "arms": arms,
        "step_table": step_table(
            {arm: arms[arm]["seed_means"] for arm in PRE_GATE}, config["steps"]
        ),
    }
    write_json(ROOT / config["paths"]["runs"] / "validation.json", result)
    report = ROOT / config["reports"] / "R1-validation.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / config["paths"]["runs"] / "validation.json", report)
    return {arm: arms[arm]["seed_means"] for arm in arms}


def v1_gru_runs(config):
    """The frozen v1 GRU runs, checked by hash only (their test predictions are not read)."""
    from pitstop.n1_v1 import FROZEN_FILES

    runs = {}
    for run_id, hashes in read_json(ROOT / config["v1"]["test_freeze"])["runs"].items():
        _, family, seed, _ = run_id.split("_")
        if family == "gru":
            verify_hashes(ROOT / "runs" / run_id, {f: hashes[f] for f in FROZEN_FILES})
            runs[seed] = {"run_id": run_id, "files_sha256": {f: hashes[f] for f in FROZEN_FILES}}
    return runs


def model_files(config, arm):
    return (*MODEL_FILES, LAP_FILE) if config["arms"][arm]["lap_time"] else MODEL_FILES


def source_hashes(config):
    processed = config["v1"]["processed"]
    files = [
        f"{config['v1']['raw']}/manifest.json",
        f"{config['v1']['raw']}/laps.parquet",
        config["config_file"],
        config["v1"]["gru"],
        config["v1"]["splits"],
        config["v1"]["test_freeze"],
        config["v1"]["test_report"],
        f"{processed}/preprocess.json",
        *CODE_FILES,
    ]
    payloads = read_json(ROOT / processed / "preprocess.json")["payload_sha256"]
    return {f: digest(ROOT / f) for f in files} | {
        f"{processed}/{name}": sha for name, sha in payloads.items()
    }


def freeze(config):
    """Hash config, code, inputs, models and thresholds of the pre-gate arms (no test read)."""
    if n2a._git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ValueError("Freeze needs a clean tracked tree")
    if (ROOT / config["paths"]["test_marker"]).exists() or (
        ROOT / config["paths"]["test"]
    ).exists():
        raise FileExistsError("The R1 test was already started; the freeze must come first")
    n2a._tracked_and_committed(f"{config['reports']}/R1-validation.json")
    models = {}
    for arm in PRE_GATE:
        for seed in config["seeds"]:
            folder = fit_folder(config, arm, seed)
            if read_json(folder / "config.json") != model_config(
                config, arm, seed, input_size(config, arm)
            ):
                raise ValueError(f"{arm} s{seed} config differs from configs/v2/r1.yaml")
            models[f"{arm}_s{seed}"] = {
                "model_dir": str(folder.relative_to(ROOT)),
                "threshold": read_json(folder / "threshold.json")["threshold"],
                "threshold_chosen_on": "validation rows of the arm",
                "files_sha256": {f: digest(folder / f) for f in model_files(config, arm)},
            }
    validation = ROOT / config["paths"]["runs"] / "validation.json"
    if digest(validation) != digest(ROOT / config["reports"] / "R1-validation.json"):
        raise ValueError("The tracked validation summary differs from runs/r1/validation.json")
    result = {
        "task": "R1",
        "status": "FROZEN; no 2025 round 13-24 row was read",
        "code_commit": n2a._commit(),
        "config": {"path": config["config_file"], "sha256": digest(ROOT / config["config_file"])},
        "source_hashes": source_hashes(config),
        "r0_v1_gru_runs": v1_gru_runs(config),
        "validation": {
            "path": f"{config['reports']}/R1-validation.json",
            "sha256": digest(validation),
        },
        "models": models,
    }
    path = ROOT / config["freeze"]
    if path.exists():
        raise FileExistsError(f"R1 freeze already written: {path}")
    write_json(path, result)
    return {"freeze": config["freeze"], "sha256": digest(path)}


def freeze_check(config):
    """Recompute every hash the R1 freeze binds."""
    record = read_json(ROOT / config["freeze"])
    n2a._tracked_and_committed(config["freeze"])
    verify_hashes(ROOT, record["source_hashes"])
    verify_hashes(ROOT, {record["validation"]["path"]: record["validation"]["sha256"]})
    for seed, run in record["r0_v1_gru_runs"].items():
        verify_hashes(ROOT / "runs" / run["run_id"], run["files_sha256"])
        if v1_gru_runs(config)[seed] != run:
            raise ValueError(f"v1 GRU {seed} differs from the freeze")
    for model in record["models"].values():
        verify_hashes(ROOT / model["model_dir"], model["files_sha256"])
    return record


# Gate ----------------------------------------------------------------------------------------


def approval_record(config, path):
    """A tracked, committed human approval bound to the R1 freeze."""
    if path is None:
        raise ValueError("This phase needs --approval with a tracked human approval file")
    relative = str(Path(path))
    n2a._tracked_and_committed(relative)
    record = read_json(ROOT / relative)
    reference = record.get("reference")
    if record.get("block") != "test" or not isinstance(reference, str) or not reference.strip():
        raise ValueError("Approval needs block 'test' and a non-empty human reference")
    if record.get("r1_freeze_sha256") != digest(ROOT / config["freeze"]):
        raise ValueError("Approval is bound to a different R1 freeze")
    return {"file": relative, "sha256": digest(ROOT / relative), **record}


def claim_test_run(config, approval):
    """Refuse a second run, then create the never-removed marker atomically."""
    marker = ROOT / config["paths"]["test_marker"]
    if marker.exists() or (ROOT / config["paths"]["test"]).exists():
        raise FileExistsError("The R1 test was already started; it runs only once")
    marker.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(handle, "w") as file:
        json.dump({"approval": approval, "started_unix": time.time()}, file, indent=2)
    return marker


def arm_inputs(config, arm, samples, x, folder):
    """Scoring inputs of an arm: lap inputs with the statistics stored at fit time, then W."""
    if config["arms"][arm]["lap_time"]:
        x, _ = with_lap_inputs(config, samples, x, stats=read_json(folder / LAP_FILE))
    if config["arms"][arm]["model"] == "bilstm":
        x = last_steps(x, config["bilstm"]["window"])
    return x


def r4_test_rows(config, samples, x):
    """Paper target on all given rows and the fixed stratified random R4 test draw."""
    keep, y = paper_target(samples)
    samples = samples.loc[keep, [*KEY, "split"]].reset_index(drop=True).assign(y=y)
    test = stratified_holdout(
        y, config["r4_test"]["fraction"], np.random.default_rng(config["r4_test"]["seed"])
    )
    return samples, x[keep], test


def r4_split(config, samples, x, seed):
    """R4 windows: the fixed test draw, then the R3L treatment of the other windows."""
    samples, x, test = r4_test_rows(config, samples, x)
    y = samples.y.to_numpy()
    rest = np.flatnonzero(~test)
    rng = np.random.default_rng(seed)
    val = np.zeros(len(y), dtype=bool)
    val[rest] = stratified_holdout(y[rest], config["random_validation"]["fraction"], rng)
    train = ~test & ~val
    info = {}
    if config["arms"]["R4"]["lap_time"]:
        x, info["lap_inputs"] = with_lap_inputs(config, samples, x, fit_rows=train)
    x = last_steps(x, config["bilstm"]["window"])
    info |= {"real_train_windows": int(train.sum()), "real_train_positives": int(y[train].sum())}
    x_train, y_train = smote(
        x[train],
        y[train],
        config["smote"]["k_neighbors"],
        config["smote"]["sampling_strategy"],
        rng,
    )
    keys = samples[[*KEY, "split"]]
    val_keys, test_keys = keys[val].reset_index(drop=True), keys[test].reset_index(drop=True)
    return (x_train, y_train, x[val], y[val], val_keys), test_keys, info


def fit_r4(config, seed, approval_path, splits=("train", "val", "test"), folder=None):
    """R4 trains on windows of every 2022-2025 race; only after the approval and before scoring."""
    if splits == ("train", "val", "test"):
        approval_record(config, approval_path)
        if (ROOT / config["paths"]["test_marker"]).exists():
            raise FileExistsError("The R1 test was already scored; R4 cannot be refitted")
        freeze_check(config)
    samples, x = load_block(config, splits)
    data, test_keys, info = r4_split(config, samples, x, seed)
    folder = folder or fit_folder(config, "R4", seed)
    model = model_config(config, "R4", seed, input_size(config, "R4"))
    meta = train_and_save(config, model, folder, *data, info | {"arm": "R4"})
    test_keys.to_parquet(folder / "test_keys.parquet", index=False)
    return meta


# Scoring -------------------------------------------------------------------------------------


def r0_frames(config, split):
    """R0: the frozen v1 GRU's saved predictions (ours target) and frozen thresholds."""
    if split == "test":
        from pitstop.n1_v1 import v1_runs  # checks hashes and reproduces the v1 test AP

        runs = v1_runs(config["v1"]["test_freeze"])
        folders = {name[4:]: f for name, f in runs.items() if name.startswith("gru_")}
    else:
        folders = {s: ROOT / "runs" / r["run_id"] for s, r in v1_gru_runs(config).items()}
    frames, thresholds = {}, {}
    for seed, folder in sorted(folders.items()):
        rows = pd.read_parquet(folder / "predictions.parquet", filters=[("split", "==", split)])
        frames[seed] = rows[[*KEY, "split", "y", "score"]].reset_index(drop=True)
        thresholds[seed] = read_json(folder / "threshold.json")["threshold"]
    return frames, thresholds


def score_arms(config, split, r4_folders, output):
    """Score R0-R4 on one block; `split` is 'test' after the gate or 'val' in the dry run."""
    record = read_json(ROOT / config["freeze"])
    bootstrap_config = config["bootstrap"]
    samples, x = load_block(config, (split,))
    keep, y_paper = paper_target(samples)
    paper_rows = samples.loc[keep, [*KEY, "split"]].reset_index(drop=True).assign(y=y_paper)
    r0, r0_thresholds = r0_frames(config, split)
    frames, thresholds = {"R0": r0}, {"R0": r0_thresholds}
    for arm in PRE_GATE:
        frames[arm], thresholds[arm] = {}, {}
        for seed in config["seeds"]:
            model = record["models"][f"{arm}_s{seed}"]
            folder = ROOT / model["model_dir"]
            arm_x = arm_inputs(config, arm, paper_rows, x[keep], folder)
            frames[arm][f"s{seed}"] = paper_rows.assign(score=score(config, folder, arm_x))
            thresholds[arm][f"s{seed}"] = model["threshold"]
    frames["R4"], thresholds["R4"] = {}, {}
    for seed, folder in r4_folders.items():
        test_keys = pd.read_parquet(folder / "test_keys.parquet")
        rows, r4_x = r4_rows(config, test_keys, split, folder)
        frames["R4"][f"s{seed}"] = rows.assign(score=score(config, folder, r4_x))
        thresholds["R4"][f"s{seed}"] = read_json(folder / "threshold.json")["threshold"]
    arms = {}
    for arm, by_seed in frames.items():
        unit = "row" if arm == "R4" else "race"
        per_seed = {}
        for name, rows in by_seed.items():
            rows.to_parquet(output / f"{arm}-{name}.parquet", index=False)
            per_seed[name] = {
                "threshold": thresholds[arm][name],
                "rows": len(rows),
                "positives": int(rows.y.sum()),
                "races": int(rows.race_id.nunique()),
                "point": measures(rows.y, rows.score, thresholds[arm][name]),
                "bootstrap": bootstrap(
                    rows,
                    thresholds[arm][name],
                    unit,
                    bootstrap_config["samples"],
                    bootstrap_config["seed"],
                ),
            }
        arms[arm] = {"per_seed": per_seed, "seed_means": seed_means(per_seed)}
    return {
        "split": split,
        "r1_freeze_sha256": digest(ROOT / config["freeze"]),
        "code_commit": n2a._commit(),
        "targets": target_stats(config, samples, x),
        "arms": arms,
        "step_table": step_table({arm: arms[arm]["seed_means"] for arm in arms}, config["steps"]),
    }


def r4_rows(config, test_keys, split, folder):
    """Rows and inputs of the R4 test draw (rebuilt from all splits; checks the stored keys)."""
    splits = ("train", "val", "test") if split == "test" else ("train", "val")
    samples, x, test = r4_test_rows(config, *load_block(config, splits))
    rows = samples[test].reset_index(drop=True)
    if not rows[list(test_keys.columns)].equals(test_keys):
        raise ValueError("The R4 test draw differs from the keys stored at fit time")
    return rows, arm_inputs(config, "R4", rows, x[test], folder)


def check_r0(config, result):
    """R0 seed means must equal the experiment 1 test report."""
    reported = read_json(ROOT / config["v1"]["test_report"])["models"]["gru"]
    means = result["arms"]["R0"]["seed_means"]
    for ours, theirs in (("average_precision", "average_precision"), ("f1", "f1")):
        if not np.isclose(means[ours], reported[theirs]["mean"]):
            raise ValueError(f"R0 {ours} differs from reports/test-v1.json")
    return {name: reported[name]["mean"] for name in ("average_precision", "f1")}


def score_test(config, approval_path):
    """Score R0-R4 once on the test rows; needs the approval and all three R4 fits."""
    approval = approval_record(config, approval_path)
    freeze_check(config)
    r4 = {seed: fit_folder(config, "R4", seed) for seed in config["seeds"]}
    for seed, folder in r4.items():
        if read_json(folder / "config.json") != model_config(
            config, "R4", seed, input_size(config, "R4")
        ):
            raise ValueError(f"R4 s{seed} config differs from configs/v2/r1.yaml")
    claim_test_run(config, approval)
    with n2a.publish_dir(ROOT / config["paths"]["test"]) as stage:
        result = score_arms(config, "test", r4, stage)
        result["r0_reported_in_test_v1"] = check_r0(config, result)
        result["approval"] = approval
        result["r4_fits"] = {
            f"s{s}": read_json(f / "meta.json")
            | {
                "files_sha256": {
                    n: digest(f / n) for n in (*model_files(config, "R4"), "test_keys.parquet")
                }
            }
            for s, f in r4.items()
        }
        write_json(stage / "result.json", result)
    shutil.copyfile(
        ROOT / config["paths"]["test"] / "result.json", ROOT / config["reports"] / "R1-test.json"
    )
    return {arm: value["seed_means"] for arm, value in result["arms"].items()}


def dry_run(config, epochs=1):
    """The scoring code on 2025 rounds 1-12 with a short R4 on train and val rows (mechanics)."""
    freeze_check(config)
    short = config | {"bilstm": config["bilstm"] | {"max_epochs": epochs}}
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        r4 = {}
        for seed in config["seeds"][:1]:
            r4[seed] = temp / "R4" / f"s{seed}"
            fit_r4(short, seed, None, splits=("train", "val"), folder=r4[seed])
        (temp / "out").mkdir()
        result = score_arms(short, "val", r4, temp / "out")
    summary = {
        "note": "mechanics check on 2025 rounds 1-12: R1-R3 chose thresholds there, so values "
        "mean nothing; R4 is a one-epoch fit on 2022-2025 rounds 1-12",
        "rows": {
            arm: {s: v["rows"] for s, v in a["per_seed"].items()}
            for arm, a in result["arms"].items()
        },
        "seed_means": {arm: a["seed_means"] for arm, a in result["arms"].items()},
    }
    write_json(ROOT / config["paths"]["runs"] / "dry-run.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = ("fit", "validate", "freeze", "freeze-check", "dry-run", "fit-r4", "score")
    parser.add_argument("phase", choices=phases)
    parser.add_argument("--arm", choices=PRE_GATE)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--approval", help="tracked approval file (fit-r4 and score only)")
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.approval is not None and args.phase not in ("fit-r4", "score"):
        raise ValueError("Approval only applies to fit-r4 and score")
    if args.phase == "fit":
        result = fit(config, args.arm, args.seed)
    elif args.phase == "fit-r4":
        result = fit_r4(config, args.seed, args.approval)
    elif args.phase == "score":
        result = score_test(config, args.approval)
    else:
        actions = {"validate": validate, "freeze": freeze, "dry-run": dry_run}
        result = actions.get(args.phase, freeze_check)(config)
        if args.phase == "freeze-check":
            result = "R1 freeze verified"
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
