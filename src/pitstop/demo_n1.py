"""Export the experiment 2 networks dashboard pack (demo/n1/) from the single N1 test run.

Reads saved files only: the N1 test predictions, N1-test.json and N1-freeze.json. It copies
values and per-race alert episodes for the nine networks (MLP, GRU, TCN x seeds 42-44); it
trains, scores and evaluates nothing. Uses the demo/v2 pack layout so the app reads both alike.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from pitstop.demo_v2 import COLUMNS, _code_commit, _dump, _sha256, check_totals, episodes, metrics

NETWORKS = tuple(f"{n}_s{s}" for n in ("mlp", "gru", "tcn") for s in (42, 43, 44))
PAYLOAD = ("predictions.parquet", "episodes.parquet", "metrics.json", "thresholds.json")
# Published release with the N1 test outputs.
ARCHIVE = {"release": "runs-v2-n1-test", "asset": "runs-v2-n1-test.tar.gz"}


def export(
    run_dir="runs/v2/n1/test",
    result_path="reports/single-driver-v2/N1-test.json",
    freeze_path="reports/single-driver-v2/N1-freeze.json",
    events="data/raw/v1/events.json",
    output_dir="demo/n1",
    code_commit=None,
):
    """Write the N1 pack and return its metadata."""
    run_dir, out = Path(run_dir), Path(output_dir)
    commit = code_commit or _code_commit(out)
    result_bytes = Path(result_path).read_bytes()
    if (run_dir / "result.json").read_bytes() != result_bytes:
        raise ValueError("The run directory is not the N1 test run in N1-test.json")
    result = json.loads(result_bytes)
    if result["block"] != "test":
        raise ValueError("Only the approved N1 test run can be exported")
    freeze_bytes = Path(freeze_path).read_bytes()
    if result["freeze_sha256"] != _sha256(freeze_bytes):
        raise ValueError("N1-test.json was not produced under this N1-freeze.json")
    freeze = json.loads(freeze_bytes)

    frames = [pd.read_parquet(run_dir / f"{m}.parquet").assign(model=m) for m in NETWORKS]
    predictions = pd.concat(frames, ignore_index=True)[COLUMNS]
    eligibility = result["eligibility"]
    for model, rows in predictions.groupby("model"):
        if (
            sorted(rows.race_id.unique()) != eligibility["eligible_races"]
            or len(rows) != eligibility["scored_laps"]
            or int(rows.y.sum()) != eligibility["labelled_changes"]
        ):
            raise ValueError(f"Saved predictions differ from the N1 eligibility for {model}")
    predictions = predictions.sort_values(["model", "race_id", "lap_number"], ignore_index=True)

    table = episodes(result, NETWORKS)
    check_totals(table, result, NETWORKS)
    scores = predictions[["model", "race_id", "target_lap", "score"]].rename(
        columns={"target_lap": "forecast_lap", "score": "alert_score"}
    )
    scores["forecast_lap"] = scores.forecast_lap.astype("Int64")
    table = table.merge(scores, on=["model", "race_id", "forecast_lap"], how="left")
    if table.loc[table.forecast_lap.notna(), "alert_score"].isna().any():
        raise ValueError("An alert has no saved score at its forecast lap")

    thresholds = {m: freeze["models"][m]["threshold"] for m in NETWORKS}
    if any(thresholds[m] != result["thresholds"][m] for m in NETWORKS):
        raise ValueError("Frozen thresholds differ from the thresholds of the N1 test run")

    out.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    table.to_parquet(out / "episodes.parquet", index=False)
    # The network-versus-baseline comparisons are in N1.md; the pack shows the networks only.
    _dump(out / "metrics.json", metrics(result, NETWORKS) | {"comparisons": {}})
    _dump(out / "thresholds.json", thresholds)
    names = {e["race_id"]: e["event_name"] for e in json.loads(Path(events).read_text())}
    meta = {
        "source": "single approved N1 test run, 2025 rounds 13-24 (Verstappen, Red Bull)",
        "models": list(NETWORKS),
        "event_names": {race: names[race] for race in eligibility["eligible_races"]},
        "source_sha256": {
            "N1-test.json": _sha256(result_bytes),
            "N1-freeze.json": _sha256(freeze_bytes),
        },
        "release_archive": ARCHIVE,
        "export_git_commit": commit,
        "payload_sha256": {name: _sha256((out / name).read_bytes()) for name in PAYLOAD},
    }
    _dump(out / "metadata.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="demo/n1")
    args = parser.parse_args()
    meta = export(output_dir=args.output_dir)
    print(json.dumps(meta["payload_sha256"], indent=2))


if __name__ == "__main__":
    main()
