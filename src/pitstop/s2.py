"""Prepare, fit, and score the fixed six-model S2 comparison offline."""

import argparse
import subprocess
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import (
    BUNDLES,
    checked_bundle,
    digest,
    make_source,
    verify_hashes,
    write_bundle,
)
from pitstop.s2_metrics import comparison, prediction_rows

CONFIG = ROOT / "configs/v2/s2.yaml"
CODE_FILES = (
    "src/pitstop/s2.py",
    "src/pitstop/s2_data.py",
    "src/pitstop/s2_metrics.py",
    "src/pitstop/train.py",
    "src/pitstop/predict.py",
    "src/pitstop/models/baselines.py",
    "src/pitstop/models/mlp.py",
    "src/pitstop/metrics.py",
    "src/pitstop/splits.py",
    "src/pitstop/labels.py",
    "src/pitstop/features.py",
    "src/pitstop/contracts.py",
    "src/pitstop/dataset.py",
    "src/pitstop/ingest.py",
    "uv.lock",
)


@contextmanager
def publish_dir(destination):
    """Publish a complete phase once, with an exclusive lock against competing runs."""
    destination.parent.mkdir(exist_ok=True, parents=True)
    lock = destination.with_name(f".{destination.name}.lock")
    lock.mkdir()
    try:
        if destination.exists():
            raise FileExistsError(f"S2 phase already complete: {destination}")
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
            stage = Path(temp)
            yield stage
            stage.rename(destination)
    finally:
        lock.rmdir()


def _payload_hashes(root):
    return {
        str(path.relative_to(root)): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _source_hashes(config):
    paths = config["paths"]
    files = [
        str(CONFIG.relative_to(ROOT)),
        f"{paths['raw']}/manifest.json",
        *(paths[key] for key in ("accepted_manifest", "roster", "v1_splits", "protocol")),
        *CODE_FILES,
    ]
    return {file: digest(ROOT / file) for file in files}


def prepare(config):
    """Build and freeze all producer payloads before any fit consumes them."""
    import pandas as pd

    output = ROOT / config["paths"]["processed"]
    hashes = _source_hashes(config)
    with publish_dir(output) as stage:
        blocks, audit = make_source(config, stage)
        source = pd.read_parquet(stage / "unscaled.parquet")
        for name in BUNDLES:
            write_bundle(stage, source, name)
        freeze = {
            "producer_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            "race_blocks": blocks,
            "source_hashes": hashes,
            "payloads": _payload_hashes(stage),
            "cutoff_audit": audit,
            "scalers": {name: read_json(stage / name / "preprocess.json") for name in BUNDLES},
        }
        for name in BUNDLES:
            checked_bundle(stage, freeze, name)
        verify_hashes(ROOT, hashes)
        write_json(stage / "inputs.json", freeze)
    return audit


def _verified_inputs(config):
    processed = ROOT / config["paths"]["processed"]
    frozen = read_json(processed / "inputs.json")
    if _source_hashes(config) != frozen["source_hashes"]:
        verify_hashes(ROOT, frozen["source_hashes"])
        raise ValueError("S2 source file set differs from the frozen producer")
    verify_hashes(processed, frozen["payloads"])
    return frozen, {name: checked_bundle(processed, frozen, name) for name in BUNDLES}


def _resolved_config(config, spec):
    kind = spec["model"]
    resolved = spec | {"seed": config["seed"]}
    if kind == "mlp":
        return resolved | {
            "training": config["training"],
            "architecture": config["architecture"] | {"input_size": len(BUNDLES[spec["bundle"]])},
        }
    return resolved | {"parameters": config["parameters"][kind]}


def _fit(model, folder, x_train, y_train, x_val, y_val):
    from pitstop.train import baselines, fit_torch, torch

    kind = model["model"]
    if kind == "mlp":
        state, history = fit_torch(model, x_train, y_train, x_val, y_val)
        torch.save(state, folder / "model.pt")
    else:
        fitted, history = baselines.fit(model, x_train, y_train, x_val, y_val)
        baselines.save(fitted, kind, folder)
    write_json(folder / "history.json", history)


def _score(model, folder, matrix):
    from pitstop.train import _scores, baselines, build_model, torch

    kind = model["model"]
    if kind == "mlp":
        module = build_model(model)
        module.load_state_dict(
            torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        )
        return _scores(module, torch.from_numpy(matrix))
    return baselines.score(baselines.load(kind, folder), matrix)


def _coverage(processed, block):
    records = {
        race: row
        for race, row in read_json(processed / "coverage.json").items()
        if row["block"] == block
    }
    reasons = Counter()
    for record in records.values():
        reasons.update(record["omitted_by_reason"])
    return {
        "grid_entries": len(records),
        "eligible_races": sum(bool(r["scored_rows"]) for r in records.values()),
        "scored_rows": sum(r["scored_rows"] for r in records.values()),
        "positives": sum(r["positive_stops"] for r in records.values()),
        "unlabelled_real_laps_by_reason": dict(reasons),
        "generated_laps_in_eligible_races": sum(
            len(r["generated_laps"]) for r in records.values() if r["scored_rows"]
        ),
        "missing_raw_lap_keys_in_eligible_races": sum(
            len(r["missing_raw_lap_keys_through_last_observed"])
            for r in records.values()
            if r["scored_rows"]
        ),
        "races": records,
    }


def fit(config):
    """Train six fixed fits and freeze 2024 thresholds; never call a model on historical rows."""
    import pandas as pd

    from pitstop.metrics import select_threshold

    _, bundles = _verified_inputs(config)
    processed = ROOT / config["paths"]["processed"]
    destination = ROOT / config["paths"]["runs"] / "frozen"
    predictions, thresholds = {}, {}
    with publish_dir(destination) as stage:
        for name, spec in config["models"].items():
            folder = stage / name
            folder.mkdir()
            model = _resolved_config(config, spec)
            write_json(folder / "config.json", model)
            samples, matrix = bundles[model["bundle"]]
            fit_rows = samples.block.eq("fit").to_numpy()
            val_rows = samples.block.eq("selection").to_numpy()
            y = samples.y.to_numpy()
            _fit(model, folder, matrix[fit_rows], y[fit_rows], matrix[val_rows], y[val_rows])
            scores = _score(model, folder, matrix[val_rows])
            threshold, f1 = select_threshold(y[val_rows], scores)
            write_json(
                folder / "threshold.json",
                {
                    "threshold": threshold,
                    "chosen_on": "selection",
                    "selection_f1": f1,
                    "tie_break": "largest",
                },
            )
            predictions[name] = prediction_rows(samples.loc[val_rows], scores, "selection")
            predictions[name].to_parquet(folder / "selection.parquet", index=False)
            thresholds[name] = threshold

        validation = comparison(predictions, thresholds, config["bootstrap"])
        validation["coverage"] = _coverage(processed, "selection")
        write_json(stage / "selection.json", validation)
        freeze = {
            "inputs_sha256": digest(processed / "inputs.json"),
            "packages": {
                name: version(name)
                for name in ("numpy", "pandas", "scikit-learn", "torch", "pyarrow")
            },
            "models": {
                name: {
                    "config": read_json(stage / name / "config.json"),
                    "threshold": read_json(stage / name / "threshold.json"),
                    "history": read_json(stage / name / "history.json"),
                }
                for name in config["models"]
            },
            "selection_keys_sha256": _selection_keys_hash(
                pd.read_parquet(stage / "constant/selection.parquet")
            ),
            "validation_leakage_audit": validation["leakage_audit"],
            "payloads": _payload_hashes(stage),
        }
        write_json(stage / "models.json", freeze)
    return validation["leakage_audit"]


def _selection_keys_hash(frame):
    import hashlib

    from pitstop.contracts import KEY

    return hashlib.sha256(
        frame[[*KEY, "y"]].to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()


def historical(config):
    """Apply the six frozen fits once to exactly the S2 historical block."""
    _, bundles = _verified_inputs(config)
    processed = ROOT / config["paths"]["processed"]
    runs = ROOT / config["paths"]["runs"]
    frozen = runs / "frozen"
    lock = read_json(frozen / "models.json")
    verify_hashes(processed, {"inputs.json": lock["inputs_sha256"]})
    verify_hashes(frozen, lock["payloads"])
    if lock["validation_leakage_audit"]["required"]:
        raise ValueError("D8 validation leakage alarm needs an audit before historical scoring")

    predictions, thresholds = {}, {}
    with publish_dir(runs / "historical") as stage:
        for name, spec in config["models"].items():
            folder = frozen / name
            model = read_json(folder / "config.json")
            if model != _resolved_config(config, spec):
                raise ValueError(f"S2 model configuration differs for {name}")
            samples, matrix = bundles[model["bundle"]]
            rows = samples.block.eq("historical").to_numpy()
            threshold = read_json(folder / "threshold.json")
            if threshold["chosen_on"] != "selection":
                raise ValueError(f"S2 historical threshold for {name} was not chosen on 2024")
            probabilities = _score(model, folder, matrix[rows])
            predictions[name] = prediction_rows(samples.loc[rows], probabilities, "historical")
            predictions[name].to_parquet(stage / f"{name}.parquet", index=False)
            thresholds[name] = threshold["threshold"]

        result = comparison(predictions, thresholds, config["bootstrap"])
        result["coverage"] = _coverage(processed, "historical")
        result["models_sha256"] = digest(frozen / "models.json")
        result["keys_and_labels_sha256"] = _selection_keys_hash(next(iter(predictions.values())))
        result["prediction_sha256"] = _payload_hashes(stage)
        write_json(stage / "comparison.json", result)
    return result["leakage_audit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "historical"))
    args = parser.parse_args()
    action = {"prepare": prepare, "fit": fit, "historical": historical}[args.phase]
    print(action(yaml.safe_load(CONFIG.read_text())))


if __name__ == "__main__":
    main()
