"""Export the experiment 2 dashboard pack (demo/v2/) from the single approved U4 test run.

Reads saved files only: the U4 predictions, U4-test.json and U2-freeze.json. It copies
values and per-race episodes; it trains, scores and evaluates nothing.
"""

import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

MODELS = ("traffic_logreg", "focal_logreg", "all_driver_logreg", "constant")
COLUMNS = [
    "model",
    "race_id",
    "driver_number",
    "lap_number",
    "y",
    "sc",
    "vsc",
    "special_tyre_rule",
    "score",
    "target_lap",
]
CLASSES = {-2: "early", -1: "timely", 0: "timely", 1: "late"}
TOTALS = ("alerts", "stops", "detected", "missed", "false_alarms", "timely", "early", "late")
# Published release runs-v2-s2s3, asset runs-v2-u3.tar.gz (U3 outputs and the U4 test run).
ARCHIVE = {
    "release": "runs-v2-s2s3",
    "asset": "runs-v2-u3.tar.gz",
    "sha256": "e7c1cf38cfd4ce24a2891d9d66c7b9c378d381bd2c4de61afc33fddee3b826be",
}
PAYLOAD = ("predictions.parquet", "episodes.parquet", "metrics.json", "thresholds.json")


def _dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def episodes(result, models=MODELS):
    """One row per alert episode and per labelled stop, copied from U4 per-race timing."""
    rows = []
    for model in models:
        races = result["secondary"]["models"][model]["races"]
        for race, record in sorted(races.items()):
            timing = record["alert_timing"]
            for match in timing["matches"]:
                rows.append(
                    (
                        model,
                        race,
                        match["forecast_lap"] - 1,
                        match["forecast_lap"],
                        match["stop_lap"],
                        match["error"],
                        CLASSES[match["error"]],
                    )
                )
            for lap in timing["unmatched_forecast_laps"]:
                rows.append((model, race, lap - 1, lap, None, None, "false_alarm"))
            for lap in timing["missed_stop_laps"]:
                rows.append((model, race, None, None, lap, None, "missed"))
    frame = pd.DataFrame(
        rows,
        columns=["model", "race_id", "alert_lap", "forecast_lap", "stop_lap", "offset", "class"],
    )
    for column in ("alert_lap", "forecast_lap", "stop_lap", "offset"):
        frame[column] = frame[column].astype("Int64")
    order = ["model", "race_id", "forecast_lap", "stop_lap"]
    return frame.sort_values(order, na_position="last", ignore_index=True)


def episode_totals(frame):
    """Totals implied by the episode rows, in the U4 alert_timing vocabulary."""
    totals = {}
    for model, rows in frame.groupby("model"):
        kind = rows["class"]
        alerts = int(rows.forecast_lap.notna().sum())
        stops = int(rows.stop_lap.notna().sum())
        detected = int((rows.forecast_lap.notna() & rows.stop_lap.notna()).sum())
        totals[model] = {
            "alerts": alerts,
            "stops": stops,
            "detected": detected,
            "missed": int(kind.eq("missed").sum()),
            "false_alarms": int(kind.eq("false_alarm").sum()),
            "timely": int(kind.eq("timely").sum()),
            # U4 counts offsets -2 and -1 as early; -1 is also timely.
            "early": int(rows.offset.isin([-2, -1]).sum()),
            "late": int(kind.eq("late").sum()),
        }
    return totals


def check_totals(frame, result, models=MODELS):
    """Fail unless every episode total equals the U4 aggregate exactly."""
    found = episode_totals(frame)
    for model in models:
        expected = result["secondary"]["models"][model]["alert_timing"]
        if found.get(model) != {key: expected[key] for key in TOTALS}:
            raise ValueError(f"Episode totals differ from U4-test.json for {model}")


def _interval(record):
    return {"lower": record["lower"], "upper": record["upper"]}


def metrics(result, names=MODELS):
    """Copy the displayed values from U4-test.json; nothing is recomputed."""
    models = {}
    for model in names:
        record = result["secondary"]["models"][model]
        overall = record["groups"]["overall"]
        ci = overall["confidence_intervals"]
        models[model] = {
            "threshold": result["thresholds"][model],
            "timely_rate": result["primary"][model]["timely_rate"],
            "false_alarms_per_race": result["primary"][model]["false_alarms_per_race"],
            "alert_timing": {key: record["alert_timing"][key] for key in TOTALS},
            "average_precision": overall["average_precision"],
            "average_precision_ci95": _interval(ci["average_precision"]),
            "f1": overall["f1"],
            "f1_ci95": _interval(ci["f1"]),
            "races": {
                race: {key: r["alert_timing"][key] for key in TOTALS}
                for race, r in sorted(record["races"].items())
            },
        }
    comparisons = {
        name: {
            "outcome": value["outcome"],
            "left_timely_rate": value["timely_rate"]["left_timely_rate"],
            "right_timely_rate": value["timely_rate"]["right_timely_rate"],
            "difference": value["timely_rate"]["difference"],
            "interval": _interval(value["timely_rate"]["interval"]),
            "level": value["timely_rate"]["bootstrap"]["level"],
        }
        for name, value in result["comparisons"].items()
    }
    eligibility = result["eligibility"]
    return {
        "block": result["block"],
        "eligibility": {
            key: eligibility[key]
            for key in (
                "grid_entries",
                "eligible_races",
                "scored_laps",
                "labelled_changes",
                "special_tyre_rule_races",
                "grid_entries_without_scored_laps",
            )
        },
        "models": models,
        "comparisons": comparisons,
        "leakage_audit": result["leakage_audit"],
    }


def _check_archive(archive, run_dir):
    """Verify the release archive hash and that the local run files are its members."""
    data = Path(archive).read_bytes()
    if _sha256(data) != ARCHIVE["sha256"]:
        raise ValueError("Release archive SHA-256 differs from runs-v2-u3.tar.gz")
    with tarfile.open(archive, "r:gz") as tar:
        for name in (*(f"{m}.parquet" for m in MODELS), "result.json"):
            member = tar.extractfile(f"runs/v2/u3/test/{name}")
            if member is None or member.read() != (run_dir / name).read_bytes():
                raise ValueError(f"Local {name} differs from the release archive")


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _code_commit(out):
    """The last commit touching code; refuses a dirty tree outside the output directory."""
    exclude = []
    if out.resolve().is_relative_to(Path.cwd().resolve()):
        exclude = [f":(exclude){out.resolve().relative_to(Path.cwd().resolve())}"]
    if _git("status", "--porcelain", "--", ".", *exclude).strip():
        raise ValueError("export requires a clean committed revision")
    # Committing demo/v2 afterwards does not change the recorded commit.
    return _git("log", "-1", "--format=%H", "--", "src", "pyproject.toml", "uv.lock").strip()


def export(
    run_dir="runs/v2/u3/test",
    result_path="reports/single-driver-v2/U4-test.json",
    freeze_path="reports/single-driver-v2/U2-freeze.json",
    events="data/raw/v1/events.json",
    output_dir="demo/v2",
    archive=None,
    code_commit=None,
):
    """Write the v2 pack and return its metadata."""
    run_dir, out = Path(run_dir), Path(output_dir)
    commit = code_commit or _code_commit(out)
    result_bytes = Path(result_path).read_bytes()
    if (run_dir / "result.json").read_bytes() != result_bytes:
        raise ValueError("The run directory is not the U4 test run in U4-test.json")
    result = json.loads(result_bytes)
    if result["block"] != "test":
        raise ValueError("Only the approved U4 test run can be exported")
    if archive is not None:
        _check_archive(archive, run_dir)
    freeze_bytes = Path(freeze_path).read_bytes()
    if result["freeze_sha256"] != _sha256(freeze_bytes):
        raise ValueError("U4-test.json was not produced under this U2-freeze.json")
    freeze = json.loads(freeze_bytes)

    frames = [pd.read_parquet(run_dir / f"{m}.parquet").assign(model=m) for m in MODELS]
    predictions = pd.concat(frames, ignore_index=True)[COLUMNS]
    eligible = result["eligibility"]["eligible_races"]
    for model, rows in predictions.groupby("model"):
        if (
            sorted(rows.race_id.unique()) != eligible
            or len(rows) != result["eligibility"]["scored_laps"]
            or int(rows.y.sum()) != result["eligibility"]["labelled_changes"]
        ):
            raise ValueError(f"Saved predictions differ from the U4 eligibility for {model}")
    predictions = predictions.sort_values(["model", "race_id", "lap_number"], ignore_index=True)

    table = episodes(result)
    check_totals(table, result)
    scores = predictions[["model", "race_id", "target_lap", "score"]].rename(
        columns={"target_lap": "forecast_lap", "score": "alert_score"}
    )
    scores["forecast_lap"] = scores.forecast_lap.astype("Int64")
    table = table.merge(scores, on=["model", "race_id", "forecast_lap"], how="left")
    if table.loc[table.forecast_lap.notna(), "alert_score"].isna().any():
        raise ValueError("An alert has no saved score at its forecast lap")

    thresholds = {m: freeze["models"][m]["threshold"] for m in MODELS[:3]}
    thresholds["constant"] = freeze["descriptive_only"]["constant"]["threshold"]
    if thresholds != result["thresholds"]:
        raise ValueError("Frozen thresholds differ from the thresholds of the U4 run")

    out.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    table.to_parquet(out / "episodes.parquet", index=False)
    _dump(out / "metrics.json", metrics(result))
    _dump(out / "thresholds.json", thresholds)
    names = {e["race_id"]: e["event_name"] for e in json.loads(Path(events).read_text())}
    meta = {
        "source": "single approved U4 test run, 2025 rounds 13-24 (Verstappen, Red Bull)",
        "models": list(MODELS),
        "candidate": "traffic_logreg",
        "event_names": {race: names[race] for race in eligible},
        "source_sha256": {
            "U4-test.json": _sha256(result_bytes),
            "U2-freeze.json": _sha256(freeze_bytes),
        },
        "release_archive": ARCHIVE | {"verified": archive is not None},
        "export_git_commit": commit,
        "payload_sha256": {name: _sha256((out / name).read_bytes()) for name in PAYLOAD},
    }
    _dump(out / "metadata.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="demo/v2")
    parser.add_argument("--archive", help="runs-v2-u3.tar.gz to verify the local run against")
    args = parser.parse_args()
    meta = export(output_dir=args.output_dir, archive=args.archive)
    print(json.dumps(meta["payload_sha256"], indent=2))


if __name__ == "__main__":
    main()
