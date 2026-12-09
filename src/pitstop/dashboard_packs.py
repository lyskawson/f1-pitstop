"""Export the D1 dashboard packs (demo/exp1/ and demo/exp2/) from saved test predictions.

Reads files only: the frozen v1 runs (experiment 1) and the single N2 test run
(experiment 2), their frozen thresholds and the v1 processed inputs for the unscaled tyre
age and `stint_deg`. Nothing is trained or scored. Alert episodes come from the S2
alert-timing code applied to saved scores and frozen thresholds; every total must equal the
reports exactly, otherwise the export stops.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.contracts import FEATURES, KEY
from pitstop.s2_metrics import alert_timing

CLASSES = {-2: "early", -1: "timely", 0: "timely", 1: "late"}
TIMING = ("stops", "alerts", "detected", "timely", "early", "late", "missed", "false_alarms")
CHECKED = (*TIMING, "false_alarms_per_race")
NETWORKS = tuple(f"{n}_s{s}" for n in ("mlp", "gru", "tcn") for s in (42, 43, 44))
STAGES = {"stage_a": "A", "stage_b": "B"}
ROW_COLUMNS = [*KEY, "target_lap", "y", "sc", "vsc", "special_tyre_rule"]
PAYLOAD = ("rows.parquet", "episodes.parquet", "metrics.json")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def code_commit(output):
    """The last commit that changed code; refuses a dirty tree outside the pack folder."""
    relative = Path(output).resolve().relative_to(Path.cwd().resolve())
    if _git("status", "--porcelain", "--", ".", f":(exclude){relative}"):
        raise ValueError("Export requires a clean committed revision")
    return _git("log", "-1", "--format=%H", "--", "src", "pyproject.toml", "uv.lock")


def tyre_inputs(processed="data/processed/v1"):
    """Unscaled tyre age and stint_deg of every v1 test row (inverting the v1 scaling)."""
    processed = Path(processed)
    scaling = json.loads((processed / "preprocess.json").read_text())["scaling"]
    samples = pd.read_parquet(processed / "samples.parquet", filters=[("split", "==", "test")])
    with np.load(processed / "tabular.npz", allow_pickle=False) as file:
        keep = np.isin(file["row_id"], samples.row_id)
        if not np.array_equal(file["row_id"][keep], samples.row_id):
            raise ValueError("v1 tabular rows are not aligned with the samples")
        x = file["X"][keep].astype("float64")
    result = samples[list(KEY)].reset_index(drop=True)
    for name in ("tyre_age", "stint_deg"):
        j = scaling["columns"].index(name)
        result[name] = x[:, FEATURES.index(name)] * scaling["scale"][j] + scaling["mean"][j]
    if (result.tyre_age - result.tyre_age.round()).abs().max() > 1e-3:
        raise ValueError("Unscaled tyre age is not a whole number of laps")
    result["tyre_age"] = result.tyre_age.round().astype("int16")
    result["stint_deg"] = result.stint_deg.round(4).astype("float32")
    return result


def episodes(frame, threshold, model):
    """Alert episodes and missed stops of one model, with per-race counts and totals."""
    aggregate, races = alert_timing(frame, threshold)
    score = frame.set_index(["race_id", "driver_number", "target_lap"]).score
    rows, per_race = [], {}
    for (race, driver), record in races.items():
        counts = per_race.setdefault(race, dict.fromkeys(TIMING, 0))
        for key in TIMING:
            counts[key] += record[key]
        for match in record["matches"]:
            lap = match["forecast_lap"]
            rows.append(
                (
                    model,
                    race,
                    driver,
                    lap - 1,
                    lap,
                    match["stop_lap"],
                    match["error"],
                    CLASSES[match["error"]],
                    score[race, driver, lap],
                )
            )
        for lap in record["unmatched_forecast_laps"]:
            rows.append(
                (
                    model,
                    race,
                    driver,
                    lap - 1,
                    lap,
                    None,
                    None,
                    "false_alarm",
                    score[race, driver, lap],
                )
            )
        for lap in record["missed_stop_laps"]:
            rows.append((model, race, driver, None, None, lap, None, "missed", None))
    columns = [
        "model",
        "race_id",
        "driver_number",
        "alert_lap",
        "forecast_lap",
        "stop_lap",
        "offset",
        "class",
        "alert_score",
    ]
    table = pd.DataFrame(rows, columns=columns)
    for column in ("alert_lap", "forecast_lap", "stop_lap", "offset"):
        table[column] = table[column].astype("Int16")
    table["alert_score"] = table.alert_score.astype("float32")
    totals = {key: aggregate[key] for key in TIMING}
    totals["timely_rate"] = totals["timely"] / totals["stops"]
    totals["false_alarms_per_race"] = totals["false_alarms"] / frame.race_id.nunique()
    return table, totals, per_race


def _event_names(events):
    return {e["race_id"]: e["event_name"] for e in json.loads(Path(events).read_text())}


def _write(out, rows, table, metrics, meta):
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "rows.parquet", index=False, compression="zstd")
    table.to_parquet(out / "episodes.parquet", index=False)
    _dump(out / "metrics.json", metrics)
    meta["payload_sha256"] = {name: _sha256(out / name) for name in PAYLOAD}
    _dump(out / "metadata.json", meta)
    return meta


# Experiment 1 ---------------------------------------------------------------------------------


def v1_runs(freeze, runs_dir):
    """{"tcn_s42": run folder, ...} for all 18 frozen v1 runs, checking the frozen files.

    metrics.json is skipped: the approved test evaluation added the test split to it after
    the freeze. Its test values are checked against the saved scores and test-v1.json.
    """
    found = {}
    for run_id, hashes in json.loads(Path(freeze).read_text())["runs"].items():
        _, model, seed, _ = run_id.split("_")
        folder = Path(runs_dir) / run_id
        for file in hashes:
            if file != "metrics.json" and _sha256(folder / file) != hashes[file]:
                raise ValueError(f"v1 run file differs from the freeze: {run_id}/{file}")
        found[f"{model}_{seed}"] = folder
    return found


def _v1_record(name, folder, frame, threshold):
    """Copied test metrics of one v1 run, after checking them against its saved scores."""
    from sklearn.metrics import average_precision_score

    group = json.loads((folder / "metrics.json").read_text())["splits"]["test"]["overall"]
    y = frame.y.to_numpy().astype(bool)
    alarms = frame.score.to_numpy() >= threshold
    hits = int((y & alarms).sum())
    checks = (
        np.isclose(average_precision_score(y, frame.score), group["average_precision"]),
        group["n_samples"] == len(frame) and group["n_positives"] == int(y.sum()),
        np.isclose(hits / y.sum(), group["recall"]),
        np.isclose(hits / alarms.sum(), group["precision"]) if alarms.any() else True,
        group["threshold"] == threshold,
    )
    if not all(checks):
        raise ValueError(f"Saved v1 test predictions do not reproduce metrics.json: {name}")
    ci = group["confidence_intervals"]["average_precision"]
    model, seed = name.split("_s")
    return {
        "model": model,
        "seed": int(seed),
        "run_id": folder.name,
        "threshold": threshold,
        "average_precision": group["average_precision"],
        "average_precision_95": [ci["lower"], ci["upper"]],
        "prevalence": group["prevalence"],
        "f1": group["f1"],
        "precision": group["precision"],
        "recall": group["recall"],
        "event_k1_f1": group["events"]["1"]["f1"],
        "event_k1_false_alarms_per_race": group["events"]["1"]["false_alarms_per_race"],
        "event_k2_f1": group["events"]["2"]["f1"],
    }


def export_exp1(
    runs_dir="runs",
    freeze="reports/test-v1-freeze.json",
    report="reports/test-v1.json",
    n2_test="reports/experiment2-n2/N2-test.json",
    processed="data/processed/v1",
    events="data/raw/v1/events.json",
    output_dir="demo/exp1",
    commit=None,
):
    """All 11 test races, all drivers, the 18 frozen v1 runs."""
    out = Path(output_dir)
    commit = commit or code_commit(out)
    folders = v1_runs(freeze, runs_dir)
    reported = {
        f"{r['model']}_s{r['seed']}": r for r in json.loads(Path(report).read_text())["runs"]
    }
    n2 = json.loads(Path(n2_test).read_text())["measures"]
    tyres = tyre_inputs(processed)
    rows, tables, records = None, [], {}
    for name, folder in sorted(folders.items()):
        frame = pd.read_parquet(folder / "predictions.parquet", filters=[("split", "==", "test")])
        frame = frame.sort_values(list(KEY), ignore_index=True)
        threshold = json.loads((folder / "threshold.json").read_text())["threshold"]
        if rows is None:
            rows = frame[[*KEY, "target_lap", "y"]].merge(
                tyres, on=list(KEY), validate="one_to_one"
            )
            if len(rows) != len(tyres):
                raise ValueError("Test predictions do not cover every v1 test row")
        elif not frame[list(KEY)].equals(rows[list(KEY)]) or not frame.y.equals(rows.y):
            raise ValueError(f"Test keys or labels differ between v1 runs: {name}")
        record = _v1_record(name, folder, frame, threshold)
        for key in ("average_precision", "f1", "event_k1_f1", "event_k1_false_alarms_per_race"):
            if record[key] != reported[name][key]:
                raise ValueError(f"metrics.json differs from test-v1.json for {name}: {key}")
        table, totals, _ = episodes(frame, threshold, name)
        reference = n2.get(f"v1 all_drivers {name}")
        if reference is not None and any(totals[k] != reference["timing"][k] for k in CHECKED):
            raise ValueError(f"Episode totals differ from N2-test.json for v1 {name}")
        record |= {
            "timing": totals,
            # N2-test.json reports episode totals for the v1 networks only; for the other
            # models the lap alarms behind them are checked through precision and recall.
            "timing_checked_against": "N2-test.json" if reference else None,
        }
        records[name] = record
        tables.append(table)
        rows[name] = frame.score.astype("float32")
    samples = pd.read_parquet(
        Path(processed) / "samples.parquet", filters=[("split", "==", "test")]
    )[[*KEY, "sc", "vsc", "special_tyre_rule"]]
    rows = rows.merge(samples, on=list(KEY), validate="one_to_one")
    rows = rows[[*ROW_COLUMNS, "tyre_age", "stint_deg", *sorted(folders)]]
    rows["target_lap"] = rows.target_lap.astype("int16")
    rows["lap_number"] = rows.lap_number.astype("int16")
    races = sorted(rows.race_id.unique())
    names = _event_names(events)
    metrics = {
        "test": {
            "races": races,
            "rows": len(rows),
            "changes": int(rows.y.sum()),
            "drivers": int(rows.driver_number.nunique()),
        },
        "runs": records,
    }
    meta = {
        "pack": "experiment 1: frozen v1 runs on 2025 rounds 13-24, all drivers",
        "models": sorted(folders),
        "event_names": {race: names[race] for race in races},
        "source_sha256": {Path(path).name: _sha256(path) for path in (freeze, report, n2_test)}
        | {
            f"{folders[n].name}/{f}": _sha256(folders[n] / f)
            for n in sorted(folders)
            for f in ("predictions.parquet", "threshold.json", "metrics.json")
        },
        "tyre_inputs": "tyre_age and stint_deg unscaled from data/processed/v1 with its "
        "preprocess.json (tyre_age rounded to whole laps, stint_deg to 4 decimals)",
        "export_git_commit": commit,
    }
    return _write(out, rows, pd.concat(tables, ignore_index=True), metrics, meta)


# Experiment 2 ---------------------------------------------------------------------------------


def start_table(measures, n2_report):
    """Verstappen seed means of v1, Stage A and Stage B, checked against the N2.md table."""
    text = Path(n2_report).read_text()
    labels = {"v1": "v1", "stage_a": "Stage A", "stage_b": "Stage B"}
    table = []
    for family in ("mlp", "gru", "tcn"):
        for side, label in labels.items():
            found = [measures[f"{side} verstappen {family}_s{s}"] for s in (42, 43, 44)]
            row = {
                "network": family,
                "side": side,
                "average_precision": float(
                    np.mean([m["summary"]["average_precision"] for m in found])
                ),
                "f1": float(np.mean([m["summary"]["f1"] for m in found])),
                "timely_rate": float(
                    np.mean([m["timing"]["timely"] / m["timing"]["stops"] for m in found])
                ),
                "false_alarms_per_race": float(
                    np.mean([m["timing"]["false_alarms_per_race"] for m in found])
                ),
            }
            line = (
                f"| {family} | {label} | {row['average_precision']:.3f} | {row['f1']:.3f} | "
                f"{row['timely_rate']:.3f} | {row['false_alarms_per_race']:.2f} |"
            )
            if line not in text:
                raise ValueError(f"Seed means differ from N2.md: {line}")
            table.append(row)
    return table


def export_exp2(
    run_dir="runs/v2/n2/test",
    result_path="reports/experiment2-n2/N2-test.json",
    n2_report="reports/experiment2-n2/N2.md",
    n2a_freeze="reports/experiment2-n2/N2a-freeze.json",
    n2b_freeze="reports/experiment2-n2/N2b-freeze.json",
    processed="data/processed/v1",
    events="data/raw/v1/events.json",
    output_dir="demo/exp2",
    commit=None,
):
    """Verstappen's 11 test races: the nine Stage A and nine Stage B networks of N2."""
    run_dir, out = Path(run_dir), Path(output_dir)
    commit = commit or code_commit(out)
    if (run_dir / "result.json").read_bytes() != Path(result_path).read_bytes():
        raise ValueError("The run directory is not the N2 test run in N2-test.json")
    result = json.loads(Path(result_path).read_text())
    if result["split"] != "test":
        raise ValueError("Only the approved N2 test run can be exported")
    frozen = {
        "stage_a": json.loads(Path(n2a_freeze).read_text())["models"],
        "stage_b": json.loads(Path(n2b_freeze).read_text())["models"],
    }
    for stage, models in frozen.items():
        if result["thresholds"][stage] != {n: m["threshold"] for n, m in models.items()}:
            raise ValueError(f"N2 test thresholds differ from the {stage} freeze")
    measures = result["measures"]
    rows, tables, records = None, [], {}
    for stage, prefix in STAGES.items():
        for name in NETWORKS:
            frame = pd.read_parquet(run_dir / f"{stage}-verstappen-{name}.parquet")
            frame = frame.sort_values(list(KEY), ignore_index=True)
            frame["target_lap"] = frame.lap_number + 1
            if rows is None:
                rows = frame[[*ROW_COLUMNS]].copy()
            elif not frame[list(KEY)].equals(rows[list(KEY)]) or not frame.y.equals(rows.y):
                raise ValueError(f"Verstappen keys differ for {stage} {name}")
            threshold = result["thresholds"][stage][name]
            model = f"{prefix}_{name}"
            table, totals, per_race = episodes(frame, threshold, model)
            reference = measures[f"{stage} verstappen {name}"]
            if any(totals[k] != reference["timing"][k] for k in CHECKED):
                raise ValueError(f"Episode totals differ from N2-test.json for {stage} {name}")
            summary = reference["summary"]
            records[model] = {
                "stage": prefix,
                "network": name.split("_s")[0],
                "seed": int(name.split("_s")[1]),
                "threshold": threshold,
                "average_precision": summary["average_precision"],
                "average_precision_95": summary["average_precision_95"],
                "f1": summary["f1"],
                "timing": totals,
                "races": per_race,
            }
            tables.append(table)
            rows[model] = frame.score.astype("float32")
    tyres = tyre_inputs(processed)
    rows = rows.merge(tyres, on=list(KEY), how="left", validate="one_to_one")
    if rows.tyre_age.isna().any():
        raise ValueError("Verstappen test rows without v1 tyre inputs")
    models = sorted(records)
    rows = rows[[*ROW_COLUMNS, "tyre_age", "stint_deg", *models]]
    rows["target_lap"] = rows.target_lap.astype("int16")
    rows["lap_number"] = rows.lap_number.astype("int16")
    races = sorted(rows.race_id.unique())
    if races != sorted({r for r in result["races"]}) or len(rows) != result["rows"]["verstappen"]:
        raise ValueError("Verstappen rows differ from the N2 test block")
    comparisons = {
        key: {
            "outcome": c["outcome"],
            "difference": c["timely_rate"]["difference"],
            "interval": c["timely_rate"]["interval"],
            "left_timely_rate": c["timely_rate"]["left_timely_rate"],
            "right_timely_rate": c["timely_rate"]["right_timely_rate"],
            "candidate_false_alarms_per_race": c["candidate_false_alarms_per_race"],
        }
        for key, c in result["verstappen_comparisons"].items()
    }
    names = _event_names(events)
    metrics = {
        "test": {
            "races": races,
            "rows": len(rows),
            "changes": int(rows.y.sum()),
            "d8_alarm": result["d8_leakage_alarm"]["required"],
        },
        "models": records,
        "comparisons": comparisons,
        "start_table": start_table(measures, n2_report),
    }
    meta = {
        "pack": "experiment 2: the single N2 test run on 2025 rounds 13-24, Verstappen",
        "models": models,
        "event_names": {race: names[race] for race in races},
        "source_sha256": {
            Path(p).name: _sha256(p) for p in (result_path, n2_report, n2a_freeze, n2b_freeze)
        }
        | {
            f"{s}-verstappen-{n}.parquet": _sha256(run_dir / f"{s}-verstappen-{n}.parquet")
            for s in STAGES
            for n in NETWORKS
        },
        "tyre_inputs": "tyre_age and stint_deg unscaled from data/processed/v1 with its "
        "preprocess.json (tyre_age rounded to whole laps, stint_deg to 4 decimals)",
        "export_git_commit": commit,
    }
    return _write(out, rows, pd.concat(tables, ignore_index=True), metrics, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", choices=("exp1", "exp2", "both"))
    args = parser.parse_args()
    # One clean-tree check for both packs, before either is written into demo/.
    commit = code_commit("demo")
    if args.pack in ("exp1", "both"):
        print(json.dumps(export_exp1(commit=commit)["payload_sha256"], indent=2))
    if args.pack in ("exp2", "both"):
        print(json.dumps(export_exp2(commit=commit)["payload_sha256"], indent=2))


if __name__ == "__main__":
    main()
