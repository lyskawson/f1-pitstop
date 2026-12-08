"""Single-run scorer for the frozen experiment 2 protocol (U1, frozen by U2).

`check` verifies the freeze and the approval/lock preconditions without reading lap data.
`score` builds one block's Verstappen inputs from the full raw field with the frozen S2/S3
feature code and scalers, scores the frozen models and applies the U1 measures and rules.
The locked test block needs a tracked human approval file and runs at most once.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from pitstop import s2, s3
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, read_json, verify_data, write_json
from pitstop.s2_data import (
    METADATA,
    correct_rule_events,
    digest,
    race_blocks,
    verify_hashes,
)
from pitstop.s3_data import TRAFFIC
from pitstop.u3_metrics import (
    false_alarms_per_race,
    outcome,
    paired_timely_bootstrap,
    race_timing,
    timely_rate,
    unresolved_visits,
)

CONFIG = "configs/v2/u3.yaml"
PAIR = list(KEY[:2])
TEST = "test"


def load_config(path=CONFIG):
    return yaml.safe_load((ROOT / path).read_text())


# Freeze check -------------------------------------------------------------------------------


def _check(path, expected, label):
    if digest(ROOT / path) != expected:
        raise ValueError(f"Freeze mismatch for {label}: {path}")


def _check_bundle(bundle):
    processed = Path(bundle["processed_dir"])
    for file, sha256 in bundle["files_sha256"].items():
        _check(processed / file, sha256, bundle["bundle"])
    scaler = processed / bundle["bundle"] / "preprocess.json"
    _check(scaler, bundle["scaler_sha256"], f"{bundle['bundle']} scaler")
    if read_json(ROOT / scaler) != bundle["scaler"]:
        raise ValueError(f"Freeze mismatch for the {bundle['bundle']} scaler contents")


def _check_model(name, model):
    folder = Path(model["model_dir"])
    for file, sha256 in model["files_sha256"].items():
        _check(folder / file, sha256, name)
    threshold = read_json(ROOT / folder / "threshold.json")
    if threshold["threshold"] != model["threshold"] or threshold["chosen_on"] != "selection":
        raise ValueError(f"Freeze mismatch for the {name} threshold")
    if read_json(ROOT / folder / "config.json") != model["config"]:
        raise ValueError(f"Freeze mismatch for the {name} config")
    _check(folder.parent / "models.json", model["models_record_sha256"], f"{name} models record")
    bundle = model["input_bundle"]
    _check(Path(bundle["processed_dir"]) / "inputs.json", model["inputs_record_sha256"], name)
    _check_bundle(bundle)
    if "base_bundle" in bundle:
        _check_bundle(bundle["base_bundle"])
        _check(Path(bundle["processed_dir"]) / "features.parquet", bundle["features_sha256"], name)


def test_races():
    splits = read_json(ROOT / "manifests/splits.json")
    return sorted(race for race, split in splits["races"].items() if split == TEST)


def freeze_check(config):
    """Recompute every hash in U2-freeze.json, then rerun the frozen S2/S3 input checks."""
    freeze = read_json(ROOT / config["freeze"])
    protocol = freeze["protocol"]
    _check(protocol["path"], protocol["sha256"], "the agreed protocol")
    _check(freeze["reproduction"]["path"], freeze["reproduction"]["sha256"], "U2 reproduction")
    for name, model in freeze["models"].items():
        _check_model(name, model)
    constant = freeze["descriptive_only"]["constant"]
    for file, sha256 in constant["files_sha256"].items():
        _check(Path(config["paths"]["constant"]) / file, sha256, "constant")
    block = freeze["test_block"]
    _check(block["source"], block["source_sha256"], "the split manifest")
    if block["races"] != test_races():
        raise ValueError("Freeze mismatch for the test race list")
    names = {config["candidate"], *(n for pair in config["comparisons"] for n in pair)}
    if names != set(freeze["models"]) or [list(p) for p in config["comparisons"]] != [
        c["name"].split(" minus ") for c in freeze["comparisons"]
    ]:
        raise ValueError("U3 config names other models or comparisons than the freeze")
    s2_config = yaml.safe_load((ROOT / config["s2_config"]).read_text())
    s2._verified_inputs(s2_config)
    s3._verified_inputs(s3.load_config(config["s3_config"]))
    return freeze, s2_config


# Approval and single-run lock ---------------------------------------------------------------


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def approval_record(path, freeze_path):
    """Return the approval reference from a tracked, committed file bound to this freeze."""
    if path is None:
        raise ValueError("The test block requires --approval with a tracked human approval file")
    relative = str(Path(path))
    if _git("ls-files", "--error-unmatch", relative).returncode != 0:
        raise ValueError(f"Approval file is not tracked by Git: {relative}")
    if _git("diff", "--quiet", "HEAD", "--", relative).returncode != 0:
        raise ValueError(f"Approval file differs from the committed version: {relative}")
    record = read_json(ROOT / relative)
    reference = record.get("reference")
    if record.get("block") != TEST or not isinstance(reference, str) or not reference.strip():
        raise ValueError("Approval needs block 'test' and a non-empty human reference")
    if record.get("freeze_sha256") != digest(ROOT / freeze_path):
        raise ValueError("Approval is bound to a different U2-freeze.json")
    return {"file": relative, "sha256": digest(ROOT / relative), **record}


def claim_test_run(config, approval):
    """Refuse a second test run, then create the never-removed marker atomically."""
    output = ROOT / config["paths"]["runs"] / TEST
    marker = ROOT / config["paths"]["test_marker"]
    if output.exists() or marker.exists():
        raise FileExistsError("The test block was already started; it runs only once")
    marker.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(handle, "w") as file:
        json.dump({"approval": approval, "started_unix": time.time()}, file, indent=2)
    return marker


def preconditions(config, block, approval_path):
    """Run every refusal before any lap, label or model is read."""
    if block not in config["blocks"]:
        raise ValueError(f"Unknown block: {block}")
    if block != TEST:
        if approval_path is not None:
            raise ValueError("Approval only applies to the test block")
        if (ROOT / config["paths"]["runs"] / block).exists():
            raise FileExistsError(f"U3 output already exists for {block}")
        return None
    return approval_record(approval_path, config["freeze"])


# Inputs -------------------------------------------------------------------------------------


def block_race_list(s2_config, block_config):
    raw = ROOT / s2_config["paths"]["raw"]
    blocks = race_blocks(read_json(raw / "events.json"), s2_config["blocks"])
    races = blocks[block_config["race_block"]]
    frozen = read_json(ROOT / s2_config["paths"]["processed"] / "inputs.json")["race_blocks"]
    if block_config["race_block"] == "locked":
        if races != test_races():
            raise ValueError("Locked S2 races differ from the test split")
    elif races != frozen[block_config["race_block"]]:
        raise ValueError("Block races differ from the frozen S2 race blocks")
    return races


def build_block(s2_config, race_block, races):
    """Labelled Verstappen rows of the block with raw-field features, before any model loads."""
    import pandas as pd

    from pitstop.features import build_features
    from pitstop.labels import build_labels
    from pitstop.s3_data import pit_visits, s3_features
    from pitstop.splits import apply_exclusions

    paths = {name: ROOT / path for name, path in s2_config["paths"].items()}
    raw = paths["raw"]
    verify_hashes(raw, {"manifest.json": digest(paths["accepted_manifest"])})
    verify_data(raw / "manifest.json")
    events = correct_rule_events(read_json(raw / "events.json"), s2_config["rule_events"])
    events = [event for event in events if event["race_id"] in races]
    field = pd.read_parquet(raw / "laps.parquet", filters=[("race_id", "in", races)])
    counts = [e for e in read_json(raw / "lap_count_evidence.json") if e["race_id"] in races]
    roster = pd.read_csv(paths["roster"], dtype=str)
    if sorted(field.race_id.unique()) != races or sorted(e["race_id"] for e in events) != races:
        raise ValueError("Block laps or events differ from the block race list")

    retained, audit = apply_exclusions(field, events, read_json(paths["v1_splits"]))
    labels, evidence = build_labels(retained)
    focal = roster.loc[roster.race_id.isin(races)]
    for column, identity in s2_config["cohort"].items():
        focal = focal.loc[focal[column].eq(identity)]
    if not focal.race_id.is_unique or sorted(focal.race_id) != races:
        raise ValueError("Expected one focal driver/team entry per block race")
    retained_pairs = retained.rename(columns={"DriverNumber": "driver_number"})[PAIR]
    eligible = focal.merge(retained_pairs.drop_duplicates(), on=PAIR, validate="one_to_one")
    context = field.loc[field.race_id.isin(eligible.race_id)]
    features = build_features(context, counts, set(eligible[PAIR].itertuples(index=False)))
    traffic = s3_features(context, roster, eligible)

    rows = labels.merge(eligible[PAIR], on=PAIR, validate="many_to_one")
    rows = rows.merge(features, on=list(KEY), how="left", validate="one_to_one")
    rows = rows.merge(traffic[[*KEY, *TRAFFIC]], on=list(KEY), how="left", validate="one_to_one")
    if rows[[*FEATURES, *TRAFFIC]].isna().any().any():
        raise ValueError("An admitted label is missing required causal features")
    special = {event["race_id"]: event["special_tyre_rule"] for event in events}
    rows = rows.assign(block=race_block, special_tyre_rule=rows.race_id.map(special))
    rows[["sc", "vsc"]] = rows[["sc", "vsc"]].astype(bool)
    rows = rows.sort_values(list(KEY), ignore_index=True)

    in_scope = pd.MultiIndex.from_frame(evidence[PAIR]).isin(
        pd.MultiIndex.from_frame(eligible[PAIR])
    )
    focal_evidence = evidence.loc[in_scope].reset_index(drop=True)
    visits = pit_visits(context)
    visits = visits.merge(eligible[PAIR], on=PAIR, validate="many_to_one")
    driver = dict(focal[PAIR].itertuples(index=False, name=None))

    def exclusions(race):
        found = [
            e["reason_code"]
            for e in audit["exclusions"]
            if e["race_id"] == race and e.get("driver_number", driver[race]) == driver[race]
        ]
        return sorted(set(found))

    return {
        "rows": rows,
        "field": context,
        "counts": counts,
        "roster": roster,
        "eligible": eligible,
        "evidence": focal_evidence,
        "visits": visits,
        "eligibility": {
            "races": races,
            "grid_entries": len(focal),
            "eligible_races": sorted(rows.race_id.unique()),
            "grid_entries_without_scored_laps": {
                race: exclusions(race) or ["no_labelled_laps"]
                for race in races
                if race not in set(rows.race_id)
            },
            "scored_laps": len(rows),
            "labelled_changes": int(rows.y.sum()),
            "special_tyre_rule_races": sorted(rows.race_id[rows.special_tyre_rule].unique()),
            "per_race": {
                race: {"scored_laps": len(r), "labelled_changes": int(r.y.sum())}
                for race, r in rows.groupby("race_id")
            },
        },
    }


def matrices(rows, freeze, candidate):
    """Apply the frozen scalers; traffic17 appends the S3 arithmetic to the focal15 columns.

    Arrays are C-ordered like the frozen .npz bundles: the BLAS path depends on memory layout,
    and a one-ulp score change can flip an alert at a threshold that equals a 2024 score.
    """
    from pitstop.dataset import apply_scaling

    traffic = freeze["models"][candidate]["input_bundle"]
    focal15 = traffic["base_bundle"]["scaler"]["scaling"]
    reference15 = freeze["models"]["all_driver_logreg"]["input_bundle"]["scaler"]["scaling"]
    added = traffic["scaler"]["scaling"]
    if traffic["bundle"] != "traffic17" or added["columns"] != list(TRAFFIC):
        raise ValueError("The frozen candidate must use the traffic17 bundle")
    x15 = apply_scaling(rows[list(FEATURES)], focal15).to_numpy("float32")
    scaled = (rows[list(TRAFFIC)] - np.array(added["mean"])) / np.array(added["scale"])
    xs = {
        "focal15": x15,
        "reference15": apply_scaling(rows[list(FEATURES)], reference15).to_numpy("float32"),
        "traffic17": np.hstack([x15, scaled.to_numpy("float32")]).astype("float32"),
    }
    return {name: np.ascontiguousarray(x) for name, x in xs.items()}


def cutoff_audit(built, settings):
    """Recompute sampled rows from the full field truncated at T(t) for all 17 runner inputs."""
    from pitstop.features import build_features
    from pitstop.s3_data import s3_features

    rows = built["rows"].set_index(list(KEY))
    samples = built["rows"].sample(
        n=min(settings["samples"], len(rows)), random_state=settings["seed"]
    )
    evidence = {entry["race_id"]: entry for entry in built["counts"]}
    columns = [*FEATURES, *TRAFFIC]
    for race, driver, lap in samples[list(KEY)].itertuples(index=False, name=None):
        current = built["field"].loc[built["field"].race_id.eq(race)]
        own = current.DriverNumber.eq(driver) & current.LapNumber.eq(lap)
        cutoff = current.loc[own, "Time"].item()
        prefix = current.loc[current.Time.le(cutoff)].copy()
        prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
        count = evidence[race]
        count = dict(count, rows=[row for row in count["rows"] if row["Time"] <= cutoff])
        local = built["eligible"].loc[built["eligible"].race_id.eq(race)]
        row = (
            build_features(prefix, [count], {(race, driver)})
            .merge(s3_features(prefix, built["roster"], local), on=list(KEY))
            .set_index(list(KEY))
        )
        np.testing.assert_allclose(
            row.loc[(race, driver, lap), columns].to_numpy(float),
            rows.loc[(race, driver, lap), columns].to_numpy(float),
            rtol=0,
            atol=settings["atol"],
        )
    return {"checked": len(samples), **settings, "feature_order": columns}


# Scoring and measures -----------------------------------------------------------------------


def score_models(config, freeze, block, samples, xs):
    from pitstop.s2_metrics import prediction_rows

    folders = {name: model["model_dir"] for name, model in freeze["models"].items()}
    folders["constant"] = config["paths"]["constant"]
    predictions, thresholds = {}, {}
    for name in config["blocks"][block]["models"]:
        folder = ROOT / folders[name]
        model = read_json(folder / "config.json")
        threshold = read_json(folder / "threshold.json")
        if threshold["chosen_on"] != "selection":
            raise ValueError(f"{name} threshold was not chosen on 2024")
        scores = s2._score(model, folder, xs[model["bundle"]])
        split = config["blocks"][block]["race_block"]
        predictions[name] = prediction_rows(samples, scores, TEST if block == TEST else split)
        thresholds[name] = threshold["threshold"]
    return predictions, thresholds


def measures(config, freeze, predictions, thresholds, built, bootstrap):
    from pitstop.metrics import paired_bootstrap

    summary = s3.comparison(predictions, thresholds, {}, bootstrap)
    leakage = summary["leakage_audit"]["required"]
    rule = freeze["primary_measure"]
    primary = {}
    for name in predictions:
        _, counts = race_timing(predictions[name], thresholds[name])
        primary[name] = {
            "timely_rate": timely_rate(counts),
            "false_alarms_per_race": false_alarms_per_race(counts),
        }
    comparisons = {}
    for left, right in config["comparisons"]:
        if left not in predictions or right not in predictions:
            continue
        paired = paired_timely_bootstrap(
            predictions[left],
            predictions[right],
            thresholds[left],
            thresholds[right],
            draws=freeze["bootstrap"]["draws"],
            seed=freeze["bootstrap"]["seed"],
            level=freeze["interval"]["level"],
        )
        candidate = primary[config["candidate"]]["false_alarms_per_race"]
        limit = rule["false_alarm_limit_per_eligible_race"]
        comparisons[f"{left} minus {right}"] = {
            "timely_rate": paired,
            "outcome": outcome(paired, candidate, limit, leakage),
            "secondary_95": paired_bootstrap(
                predictions[left],
                predictions[right],
                thresholds[left],
                thresholds[right],
                bootstrap_samples=bootstrap["samples"],
                seed=bootstrap["seed"],
            ),
        }
    visits = unresolved_visits(built["evidence"], built["visits"], predictions, thresholds)
    return {
        "primary": primary,
        "comparisons": comparisons,
        "secondary": summary,
        "unresolved_visits": visits,
        "leakage_audit": summary["leakage_audit"],
    }


def equivalence(config, freeze, s2_config, block, built, xs, predictions, secondary):
    """Compare a non-test block with the frozen S2/S3 bundles, predictions and summaries."""
    import pandas as pd

    race_block = config["blocks"][block]["race_block"]
    s2_processed = ROOT / s2_config["paths"]["processed"]
    s2_runs = ROOT / s2_config["paths"]["runs"]
    s3_processed = ROOT / s3.load_config(config["s3_config"])["paths"]["processed"]
    sources = {"focal15": s2_processed, "reference15": s2_processed, "traffic17": s3_processed}
    expected_rows = built["rows"][METADATA]
    result = {"bundles": {}, "predictions": {}, "summaries": {}}
    for bundle, root in sources.items():
        if bundle == "traffic17" and race_block != "selection":
            continue  # S3 froze traffic17 rows for the fit and selection blocks only
        frozen = pd.read_parquet(root / bundle / "samples.parquet")
        keep = frozen.block.eq(race_block).to_numpy()
        with np.load(root / bundle / "tabular.npz", allow_pickle=False) as arrays:
            x = arrays["X"][keep]
        rows = frozen.loc[keep, METADATA].reset_index(drop=True)
        result["bundles"][bundle] = {
            "keys_labels_status_equal": bool(rows.equals(expected_rows)),
            "scaled_inputs_equal": bool(np.array_equal(x, xs[bundle])),
            "rows": int(keep.sum()),
        }
    frozen_summary = {}
    if race_block == "selection":
        for name in predictions:
            folder = ROOT / (
                config["paths"]["constant"]
                if name == "constant"
                else freeze["models"][name]["model_dir"]
            )
            frozen = pd.read_parquet(folder / "selection.parquet")
            record = read_json(folder.parent / "selection.json")["models"][name]
            frozen_summary[name] = (frozen, record)
    else:
        record = read_json(s2_runs / "historical/comparison.json")
        for name in predictions:
            path = s2_runs / f"historical/{name}.parquet"
            if digest(path) != record["prediction_sha256"][f"{name}.parquet"]:
                raise ValueError(f"Frozen historical predictions changed for {name}")
            frozen_summary[name] = (pd.read_parquet(path), record["models"][name])
    for name, (frozen, record) in frozen_summary.items():
        ours = predictions[name]
        result["predictions"][name] = {
            "frame_equal": bool(frozen.equals(ours)),
            "scores_equal": bool(np.array_equal(frozen.score.to_numpy(), ours.score.to_numpy())),
        }
        mine = secondary["models"][name]
        overall, timing = record["groups"]["overall"], record["alert_timing"]
        result["summaries"][name] = {
            "record_equal": mine == record,
            "threshold": overall["threshold"] == mine["groups"]["overall"]["threshold"],
            "average_precision": overall["average_precision"]
            == mine["groups"]["overall"]["average_precision"],
            "f1": overall["f1"] == mine["groups"]["overall"]["f1"],
            "alert_timing": timing == mine["alert_timing"],
        }
    flat = [v for part in result.values() for item in part.values() for v in item.values()]
    result["all_equal"] = all(v for v in flat if isinstance(v, bool))
    return result


def score(config, block, approval_path=None):
    start = time.perf_counter()
    approval = preconditions(config, block, approval_path)
    freeze, s2_config = freeze_check(config)
    block_config = config["blocks"][block]
    marker = claim_test_run(config, approval) if block == TEST else None
    output = ROOT / config["paths"]["runs"] / block
    with s2.publish_dir(output) as stage:
        races = block_race_list(s2_config, block_config)
        built = build_block(s2_config, block_config["race_block"], races)
        eligibility = built["eligibility"] | {"recorded_before_model_load": True}
        write_json(stage / "eligibility.json", eligibility)
        if marker is not None:
            write_json(marker, read_json(marker) | {"eligibility": eligibility})
        audit = cutoff_audit(built, config["cutoff_audit"])
        xs = matrices(built["rows"], freeze, config["candidate"])
        samples = built["rows"][METADATA].reset_index(drop=True)
        samples.insert(0, "row_id", np.arange(len(samples), dtype="int64"))
        predictions, thresholds = score_models(config, freeze, block, samples, xs)
        for name, frame in predictions.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        result = {
            "block": block,
            "race_block": block_config["race_block"],
            "freeze_sha256": digest(ROOT / config["freeze"]),
            "protocol_sha256": freeze["protocol"]["sha256"],
            "code_commit": _git("rev-parse", "HEAD").stdout.strip(),
            "approval": approval,
            "eligibility": eligibility,
            "cutoff_audit": audit,
            "thresholds": thresholds,
            **measures(config, freeze, predictions, thresholds, built, s2_config["bootstrap"]),
        }
        if block != TEST:
            result["equivalence"] = equivalence(
                config, freeze, s2_config, block, built, xs, predictions, result["secondary"]
            )
        result["resources"] = s3._resources(start)
        write_json(stage / "result.json", result)
    return result


def check(config, block, approval_path=None):
    """Verify the freeze and the block preconditions; reads no lap, label or model output."""
    approval = preconditions(config, block, approval_path)
    freeze, _ = freeze_check(config)
    if block == TEST:
        marker = ROOT / config["paths"]["test_marker"]
        if marker.exists() or (ROOT / config["paths"]["runs"] / TEST).exists():
            raise FileExistsError("The test block was already started; it runs only once")
    return {
        "block": block,
        "freeze": "verified",
        "protocol_sha256": freeze["protocol"]["sha256"],
        "approval": approval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "score"))
    parser.add_argument("--block", required=True)
    parser.add_argument("--approval")
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    result = {"check": check, "score": score}[args.action](config, args.block, args.approval)
    if args.action == "check":
        print(result)
        return
    keep = ("block", "eligibility", "primary", "comparisons", "equivalence", "resources")
    summary = {key: result[key] for key in keep if key in result}
    for record in summary.get("comparisons", {}).values():
        record.pop("secondary_95")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
