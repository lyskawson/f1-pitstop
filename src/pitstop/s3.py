"""Prepare, smoke-test and fit the four S3 context ablations on the 2024 development block."""

import argparse
import platform
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from pitstop import s2
from pitstop.contracts import KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import digest, verify_hashes
from pitstop.s3_data import (
    BLOCKS,
    BUNDLES,
    CHANGE_REASONS,
    HISTORY,
    PAIR,
    TRAFFIC,
    checked_bundle,
    pit_visits,
    s3_features,
    stop_history,
    write_bundle,
)

CONFIG = ROOT / "configs/v2/s3.yaml"
PROTOCOL = "reports/single-driver-v2/S3-protocol.md"
CODE_FILES = (
    "src/pitstop/s3.py",
    "src/pitstop/s3_data.py",
    *s2.CODE_FILES,
)


def load_config(path=CONFIG):
    """Read an S3 config and remember its repository path for the source hashes."""
    path = ROOT / path
    return yaml.safe_load(path.read_text()) | {"config_file": str(path.relative_to(ROOT))}


def _s2_config(config):
    s2_config = yaml.safe_load((ROOT / config["s2_config"]).read_text())
    if s2_config["seed"] != config["seed"]:
        raise ValueError("S3 must use the S2 seed")
    return s2_config


def _s2_artifacts(s2_config, record):
    """Bind the consumed S2 inputs and frozen models to the tracked byte copies in the config."""
    inputs = ROOT / s2_config["paths"]["processed"] / "inputs.json"
    frozen = ROOT / s2_config["paths"]["runs"] / "frozen"
    for path, tracked in (
        (inputs, record["inputs"]),
        (frozen / "models.json", record["models"]),
    ):
        if digest(path) != digest(ROOT / tracked):
            raise ValueError(f"S2 artifact differs from its tracked copy: {path}")
    lock = read_json(frozen / "models.json")
    verify_hashes(frozen, lock["payloads"])
    return frozen, lock


def _source_hashes(config):
    files = [
        config["config_file"],
        config["s2_config"],
        PROTOCOL,
        *config["s2_record"].values(),
        *CODE_FILES,
    ]
    return {file: digest(ROOT / file) for file in files}


def _race_control_notes(race_control, race, driver, lap):
    notes = race_control.loc[
        race_control.race_id.eq(race)
        & race_control.Message.str.contains(f"CAR {driver} (", regex=False, na=False)
        & race_control.Message.str.contains("PENALTY", regex=False, na=False)
        & race_control.Lap.between(lap - 3, lap)
    ]
    return [{"lap": int(n.Lap), "message": n.Message} for n in notes.itertuples()]


def _visit_summary(visits):
    untimed = visits.reason_code.isin(CHANGE_REASONS) & ~visits.confirmed
    delay = (visits.confirmed_at - visits.entry).loc[visits.confirmed]
    return {
        "visits": len(visits),
        "confirmed_changes": int(visits.confirmed.sum()),
        "unresolved": int((~visits.confirmed).sum()),
        "change_evidence_without_finite_lap_times": int(untimed.sum()),
        "by_reason": visits.reason_code.value_counts().sort_index().to_dict(),
        "stint_advanced_without_confirmation": int(
            (visits.Stint_out.eq(visits.Stint_in + 1) & ~visits.confirmed).sum()
        ),
        "entry_to_confirmation_seconds": {
            q: float(delay.quantile(float(q))) for q in ("0.0", "0.5", "1.0")
        }
        if len(delay)
        else None,
    }


def _visit_audit(field, race_blocks, focal, examples, race_control):
    """Classify every real pit entry and trace stint/confirmed counts through the examples."""
    import pandas as pd

    visits = pit_visits(field)
    is_focal = visits.set_index(PAIR).index.isin(focal.set_index(PAIR).index)
    audit = {"blocks": {}, "examples": []}
    for block in BLOCKS:
        in_block = visits.race_id.isin(race_blocks[block])
        audit["blocks"][block] = {
            "full_field": _visit_summary(visits.loc[in_block]),
            "focal": _visit_summary(visits.loc[in_block & is_focal]),
        }
    for race, driver, lap in examples:
        visit = visits.loc[
            visits.race_id.eq(race) & visits.driver_number.eq(driver) & visits.in_lap.eq(lap)
        ].iloc[0]
        laps = field.loc[field.race_id.eq(race)]
        pair = pd.DataFrame({"race_id": [race], "driver_number": [driver]})
        history = stop_history(laps, pair).set_index("lap_number")
        own = laps.loc[laps.DriverNumber.eq(driver)].set_index("LapNumber")
        audit["examples"].append(
            {
                "race_id": race,
                "driver_number": driver,
                "in_lap": lap,
                "reason_code": visit.reason_code,
                "confirmed": bool(visit.confirmed),
                "race_control": _race_control_notes(race_control, race, driver, lap),
                "timeline": [
                    {
                        "lap": int(t),
                        "time": float(own.Time[t]),
                        "stint": float(own.Stint[t]),
                        "stops_done_from_stint": float(own.Stint[t] - 1),
                        "compound": own.Compound[t],
                        "tyre_life": float(own.TyreLife[t]),
                        "confirmed_changes": float(history.confirmed_changes[t]),
                        "laps_since_change": float(history.laps_since_change[t]),
                    }
                    for t in range(lap - 1, lap + 3)
                ],
            }
        )
    return audit


def _feature_coverage(rows):
    """Coverage of the four S3 inputs on exact S3 sample keys, by block and race."""
    result = {}
    for block, data in rows.groupby("block"):
        gain = data.position_gain
        result[block] = {
            "rows": len(data),
            "races": data.race_id.nunique(),
            "positives": int(data.y.sum()),
            "rows_with_confirmed_history": int(data.confirmed_changes.gt(0).sum()),
            "confirmed_changes_counts": {
                str(int(k)): int(v)
                for k, v in data.confirmed_changes.value_counts().sort_index().items()
            },
            "rows_stops_done_above_confirmed": int(
                data.stops_done.gt(data.confirmed_changes).sum()
            ),
            "rows_stops_done_below_confirmed": int(
                data.stops_done.lt(data.confirmed_changes).sum()
            ),
            "position_gain_observed_rows": int(data.gain_observed.sum()),
            "position_gain_unobserved_rows_set_to_zero": int((~data.gain_observed).sum()),
            "position_gain_counts": {
                "gained": int(gain.gt(0).sum()),
                "unchanged": int(gain.eq(0).sum()),
                "lost": int(gain.lt(0).sum()),
            },
            "rows_with_nearby_rival_pit": int(data.nearby_rival_pits_2.gt(0).sum()),
            "positives_with_nearby_rival_pit": int(
                (data.nearby_rival_pits_2.gt(0) & data.y.eq(1)).sum()
            ),
            "window_candidate_entries": int(data.nearby_candidates.sum()),
            "window_entries_without_position": int(data.nearby_unavailable.sum()),
            "rows_with_an_entry_without_position": int(data.nearby_unavailable.gt(0).sum()),
            "races_detail": {
                race: {
                    "rows": len(r),
                    "positives": int(r.y.sum()),
                    "rows_with_nearby_rival_pit": int(r.nearby_rival_pits_2.gt(0).sum()),
                    "window_candidate_entries": int(r.nearby_candidates.sum()),
                    "window_entries_without_position": int(r.nearby_unavailable.sum()),
                    "position_gain_unobserved_rows": int((~r.gain_observed).sum()),
                    "max_confirmed_changes": int(r.confirmed_changes.max()),
                }
                for race, r in data.groupby("race_id")
            },
        }
    return result


def _cutoff_audit(field, counts, s2_source, roster, focal, features, seed):
    """Recompute S2's 200 seeded training cutoffs from truncated full-field data for 19+2 inputs."""
    import numpy as np

    from pitstop.features import build_features
    from pitstop.s2_data import BUNDLES as S2_BUNDLES
    from pitstop.s2_data import teammate_context

    training = s2_source.loc[s2_source.block.eq("fit") & s2_source.focal]
    samples = training.sample(n=min(200, len(training)), random_state=seed)
    expected = samples.merge(features, on=list(KEY), validate="one_to_one").set_index(list(KEY))
    evidence = {entry["race_id"]: entry for entry in counts}
    columns = [*S2_BUNDLES["focal17"], *HISTORY, *TRAFFIC]
    for race, driver, lap in expected.index:
        current = field.loc[field.race_id.eq(race)]
        cutoff = current.loc[
            current.DriverNumber.eq(driver) & current.LapNumber.eq(lap), "Time"
        ].item()
        prefix = current.loc[current.Time.le(cutoff)].copy()
        prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
        count = evidence[race]
        count_prefix = dict(count, rows=[row for row in count["rows"] if row["Time"] <= cutoff])
        local = focal.loc[focal.race_id.eq(race)]
        row = (
            build_features(prefix, [count_prefix], {(race, driver)})
            .merge(teammate_context(prefix, roster, local), on=list(KEY), validate="one_to_one")
            .merge(s3_features(prefix, roster, local), on=list(KEY), validate="one_to_one")
            .set_index(list(KEY))
        )
        np.testing.assert_allclose(
            row.loc[(race, driver, lap), columns].to_numpy(float),
            expected.loc[(race, driver, lap), columns].to_numpy(float),
            rtol=0,
            atol=1e-6,
        )
    return {
        "checked": len(expected),
        "seed": seed,
        "atol": 1e-6,
        "sample": "S2 cutoff-audit draw: 200 focal fit-block rows",
        "feature_order": columns,
    }


def prepare(config):
    """Compute, audit and freeze the S3 inputs before any fit consumes them."""
    import pandas as pd

    s2_config = _s2_config(config)
    _s2_artifacts(s2_config, config["s2_record"])
    s2_frozen, s2_bundles = s2._verified_inputs(s2_config)
    samples, matrix = s2_bundles["focal15"]
    paths = s2_config["paths"]
    raw = ROOT / paths["raw"]
    race_blocks = {block: s2_frozen["race_blocks"][block] for block in BLOCKS}
    races = sorted(race for block in BLOCKS for race in race_blocks[block])
    field = pd.read_parquet(raw / "laps.parquet", filters=[("race_id", "in", races)])
    counts = [e for e in read_json(raw / "lap_count_evidence.json") if e["race_id"] in races]
    roster = pd.read_csv(ROOT / paths["roster"], dtype=str)
    race_control = pd.read_parquet(ROOT / config["paths"]["race_control"])
    s2_source = pd.read_parquet(ROOT / paths["processed"] / "unscaled.parquet")
    pairs = samples.loc[samples.block.isin(BLOCKS), PAIR].drop_duplicates()
    focal = roster.merge(pairs, on=PAIR, validate="one_to_one")
    hashes = _source_hashes(config)

    with s2.publish_dir(ROOT / config["paths"]["processed"]) as stage:
        features = s3_features(field, roster, focal)
        features.to_parquet(stage / "features.parquet", index=False)
        for name in BUNDLES:
            write_bundle(stage, samples, matrix, features, name)
        rows = (
            samples.loc[samples.block.isin(BLOCKS), [*KEY, "block", "y"]]
            .merge(s2_source[[*KEY, "stops_done"]], on=list(KEY), validate="one_to_one")
            .merge(features, on=list(KEY), validate="one_to_one")
        )
        write_json(stage / "coverage.json", _feature_coverage(rows))
        write_json(
            stage / "visits.json",
            _visit_audit(field, race_blocks, focal, config["visit_examples"], race_control),
        )
        audit = _cutoff_audit(field, counts, s2_source, roster, focal, features, config["seed"])
        payloads = s2._payload_hashes(stage)
        freeze = {
            "producer_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            "race_blocks": race_blocks,
            "source_hashes": hashes,
            "payloads": payloads,
            "cutoff_audit": audit,
            "scalers": {name: read_json(stage / name / "preprocess.json") for name in BUNDLES},
        }
        for name in BUNDLES:
            checked_bundle(stage, payloads, samples, matrix, name)
        verify_hashes(ROOT, hashes)
        write_json(stage / "inputs.json", freeze)
    return audit


def _verified_inputs(config):
    s2_config = _s2_config(config)
    _, s2_bundles = s2._verified_inputs(s2_config)
    processed = ROOT / config["paths"]["processed"]
    frozen = read_json(processed / "inputs.json")
    if _source_hashes(config) != frozen["source_hashes"]:
        verify_hashes(ROOT, frozen["source_hashes"])
        raise ValueError("S3 source file set differs from the frozen producer")
    verify_hashes(processed, frozen["payloads"])
    samples, matrix = s2_bundles["focal15"]
    bundles = {
        name: checked_bundle(processed, frozen["payloads"], samples, matrix, name)
        for name in BUNDLES
    }
    return s2_config, bundles


def _resolved_config(config, s2_config, spec):
    resolved = spec | {"seed": config["seed"]}
    if spec["model"] == "mlp":
        return resolved | {
            "training": s2_config["training"],
            "architecture": s2_config["architecture"]
            | {"input_size": len(BUNDLES[spec["bundle"]])},
        }
    return resolved | {"parameters": s2_config["parameters"][spec["model"]]}


def _peak_rss():
    """Peak resident memory of this process in MiB (macOS reports bytes, Linux KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if platform.system() == "Darwin" else peak / 2**10


def _resources(start):
    return {
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "peak_rss_mib": round(_peak_rss(), 1),
        "platform": platform.platform(),
        "processor": platform.machine(),
    }


def smoke(config):
    """Run one short CPU fit in a temporary directory to measure time and memory."""
    import numpy as np

    start = time.perf_counter()
    s2_config, bundles = _verified_inputs(config)
    name = config["smoke"]["model"]
    model = _resolved_config(config, s2_config, config["models"][name])
    model["training"] = model["training"] | {"max_epochs": config["smoke"]["max_epochs"]}
    samples, matrix = bundles[model["bundle"]]
    fit_rows = samples.block.eq("fit").to_numpy()
    val_rows = samples.block.eq("selection").to_numpy()
    y = samples.y.to_numpy()
    with (
        TemporaryDirectory() as temp,
        s2.publish_dir(ROOT / config["paths"]["runs"] / "smoke") as stage,
    ):
        folder = Path(temp)
        s2._fit(model, folder, matrix[fit_rows], y[fit_rows], matrix[val_rows], y[val_rows])
        scores = s2._score(model, folder, matrix[val_rows])
        result = {
            "model": name,
            "max_epochs": config["smoke"]["max_epochs"],
            "fit_rows": int(fit_rows.sum()),
            "selection_rows": int(val_rows.sum()),
            "finite_scores": bool(np.isfinite(scores).all()),
            "resources": _resources(start),
        }
        write_json(stage / "smoke.json", result)
    return result


def _summary(rows, threshold, bootstrap):
    from pitstop.s2_metrics import _metrics, alert_timing

    neutralized = rows.sc | rows.vsc
    groups = {
        "overall": rows,
        "green": rows.loc[~neutralized],
        "sc_vsc": rows.loc[neutralized],
        "special_tyre_rule": rows.loc[rows.special_tyre_rule],
    }
    records = {group: _metrics(data, threshold, bootstrap) for group, data in groups.items()}
    aggregate, race_timing = alert_timing(rows, threshold)
    by_race = {}
    for (race, driver), subset in rows.groupby(PAIR, sort=True):
        metrics = _metrics(subset, threshold, bootstrap | {"samples": 1})
        for key in ("confidence_intervals", "undefined_bootstrap_replicates"):
            del metrics[key]
        metrics["undefined"] = {
            name: reason
            for name, reason in metrics["undefined"].items()
            if not name.startswith("confidence_intervals.")
        }
        by_race[race] = {"lap_and_event": metrics, "alert_timing": race_timing[race, driver]}
    return {"groups": records, "alert_timing": aggregate, "races": by_race}


def comparison(predictions, thresholds, pairs, bootstrap):
    """Compare each S3 fit with its frozen S2 counterpart on one identical 2024 key set."""
    from pitstop.metrics import paired_bootstrap

    columns = [*KEY, "split", "y", "sc", "vsc", "special_tyre_rule"]
    reference = next(iter(predictions.values()))[columns]
    if reference.duplicated(list(KEY)).any() or not all(
        rows[columns].equals(reference) for rows in predictions.values()
    ):
        raise ValueError("S3 requires identical focal keys, labels and status across models")
    models = {
        name: _summary(rows, thresholds[name], bootstrap) for name, rows in predictions.items()
    }
    alarms = [
        {"model": name, "group": group}
        for name, record in models.items()
        for group, values in record["groups"].items()
        if any((values[metric] or 0) > 0.6 for metric in ("average_precision", "f1"))
    ]
    paired = {
        f"{left} minus {right}": paired_bootstrap(
            predictions[left],
            predictions[right],
            thresholds[left],
            thresholds[right],
            bootstrap_samples=bootstrap["samples"],
            seed=bootstrap["seed"],
        )
        for left, right in pairs.items()
    }
    return {
        "bootstrap": bootstrap | {"unit": "race", "confidence_level": 0.95, "method": "percentile"},
        "models": models,
        "paired": paired,
        "leakage_audit": {"required": bool(alarms), "triggers": alarms},
    }


def fit(config):
    """Fit four S3 models, choose 2024 stopping points and thresholds, then compare with S2."""
    import pandas as pd

    from pitstop.metrics import select_threshold
    from pitstop.s2_metrics import prediction_rows

    start = time.perf_counter()
    s2_config, bundles = _verified_inputs(config)
    s2_frozen, s2_lock = _s2_artifacts(s2_config, config["s2_record"])
    processed = ROOT / config["paths"]["processed"]
    predictions, thresholds, pairs = {}, {}, {}
    for spec in config["models"].values():
        base = spec["baseline"]
        threshold = read_json(s2_frozen / base / "threshold.json")
        if threshold["chosen_on"] != "selection":
            raise ValueError(f"S2 threshold for {base} was not chosen on 2024")
        predictions[base] = pd.read_parquet(s2_frozen / base / "selection.parquet")
        thresholds[base] = threshold["threshold"]

    with s2.publish_dir(ROOT / config["paths"]["runs"] / "frozen") as stage:
        for name, spec in config["models"].items():
            folder = stage / name
            folder.mkdir()
            model = _resolved_config(config, s2_config, spec)
            write_json(folder / "config.json", model)
            samples, matrix = bundles[model["bundle"]]
            fit_rows = samples.block.eq("fit").to_numpy()
            val_rows = samples.block.eq("selection").to_numpy()
            y = samples.y.to_numpy()
            s2._fit(model, folder, matrix[fit_rows], y[fit_rows], matrix[val_rows], y[val_rows])
            scores = s2._score(model, folder, matrix[val_rows])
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
            pairs[name] = spec["baseline"]

        result = comparison(predictions, thresholds, pairs, s2_config["bootstrap"])
        result["coverage"] = read_json(processed / "coverage.json")["selection"]
        write_json(stage / "selection.json", result)
        write_json(
            stage / "models.json",
            {
                "inputs_sha256": digest(processed / "inputs.json"),
                "s2_models_sha256": digest(s2_frozen / "models.json"),
                "baselines": {
                    base: {
                        "threshold": thresholds[base],
                        "selection_sha256": s2_lock["payloads"][f"{base}/selection.parquet"],
                    }
                    for base in set(pairs.values())
                },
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
                "selection_leakage_audit": result["leakage_audit"],
                "resources": _resources(start),
                "payloads": s2._payload_hashes(stage),
            },
        )
    return result["leakage_audit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "fit"))
    parser.add_argument("--config", default=str(CONFIG.relative_to(ROOT)))
    args = parser.parse_args()
    action = {"prepare": prepare, "smoke": smoke, "fit": fit}[args.phase]
    print(action(load_config(args.config)))


if __name__ == "__main__":
    main()
