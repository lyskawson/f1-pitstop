"""Export the D2 dashboard pack (demo/r1/) from the saved R1 test predictions.

Reads files only: the single R1 test run (runs/r1/test, release runs-r1), the frozen
thresholds (R1-freeze.json; R0 from the v1 freeze), the v1 test rows for position and SC/VSC,
and the raw laps for the lap time. Nothing is trained or scored. Every count and table must
equal R1-test.json and R1.md, otherwise the export stops.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.contracts import FEATURES, KEY
from pitstop.dashboard_packs import _dump, _event_names, _sha256, code_commit, v1_runs

ARMS = ("R0", "R1", "R1L", "R2", "R3", "R3L")  # race view; R4 tests random windows
TABLE_ARMS = (*ARMS, "R4")
SEEDS = (42, 43, 44)
PAPER_ARMS = ARMS[1:]
PAYLOAD = ("rows.parquet", "metrics.json")
MEANS = ("precision", "recall", "f1", "roc_auc", "auc_pr", "average_precision")


def score_file(name):
    """runs/r1/test file of one arm and seed: R1L_s42 -> R1L-s42.parquet."""
    return name.replace("_", "-") + ".parquet"


def v1_inputs(processed, names):
    """Unscaled v1 inputs of every test row (inverting the train-fitted scaling)."""
    processed = Path(processed)
    scaling = json.loads((processed / "preprocess.json").read_text())["scaling"]
    samples = pd.read_parquet(processed / "samples.parquet", filters=[("split", "==", "test")])
    with np.load(processed / "tabular.npz", allow_pickle=False) as file:
        keep = np.isin(file["row_id"], samples.row_id)
        if not np.array_equal(file["row_id"][keep], samples.row_id):
            raise ValueError("v1 tabular rows are not aligned with the samples")
        x = file["X"][keep].astype("float64")
    result = samples[[*KEY, "sc", "vsc", "special_tyre_rule"]].reset_index(drop=True)
    for name in names:
        j = scaling["columns"].index(name)
        result[name] = x[:, FEATURES.index(name)] * scaling["scale"][j] + scaling["mean"][j]
    return result


def lap_times(raw_laps, races):
    """Raw lap time in seconds of every real lap (in- and out-laps included)."""
    laps = pd.read_parquet(
        raw_laps,
        columns=["race_id", "DriverNumber", "LapNumber", "LapTime", "FastF1Generated"],
        filters=[("race_id", "in", list(races))],
    )
    laps = laps.loc[~laps.FastF1Generated]
    return pd.DataFrame(
        {
            "race_id": laps.race_id.astype(str),
            "driver_number": laps.DriverNumber.astype(str),
            "lap_number": laps.LapNumber.to_numpy(),
            "lap_time_s": laps.LapTime.round(3).astype("float32"),
        }
    )


def thresholds(result, freeze, v1_freeze, runs_dir):
    """Frozen threshold of every race-view arm and seed, checked against the frozen files."""
    frozen = json.loads(Path(freeze).read_text())["models"]
    gru = v1_runs(v1_freeze, runs_dir)  # checks the v1 run files against the v1 freeze
    found = {}
    for seed in SEEDS:
        value = json.loads((gru[f"gru_s{seed}"] / "threshold.json").read_text())["threshold"]
        found[f"R0_s{seed}"] = value
        for arm in PAPER_ARMS:
            model = frozen[f"{arm}_s{seed}"]
            path = Path(runs_dir).parent / model["model_dir"] / "threshold.json"
            if _sha256(path) != model["files_sha256"]["threshold.json"]:
                raise ValueError(f"threshold.json differs from the R1 freeze: {arm} s{seed}")
            value = json.loads(path.read_text())["threshold"]
            if value != model["threshold"]:
                raise ValueError(f"Threshold differs from the R1 freeze: {arm} s{seed}")
            found[f"{arm}_s{seed}"] = value
    for name, value in found.items():
        arm, seed = name.split("_")
        if value != result["arms"][arm]["per_seed"][seed]["threshold"]:
            raise ValueError(f"Threshold differs from R1-test.json: {name}")
    return found


def check_frame(frame, record, threshold, name):
    """Rows, positives, races, precision and recall of saved scores equal R1-test.json."""
    y = frame.y.to_numpy().astype(bool)
    alarms = frame.score.to_numpy() >= threshold
    hits = int((y & alarms).sum())
    point = record["point"]
    checks = (
        len(frame) == record["rows"],
        int(y.sum()) == record["positives"],
        frame.race_id.nunique() == record["races"],
        np.isclose(hits / y.sum(), point["recall"]),
        np.isclose(hits / alarms.sum(), point["precision"]) if alarms.any() else True,
    )
    if not all(checks):
        raise ValueError(f"Saved test predictions differ from R1-test.json: {name}")


def tables(result, report):
    """Results and step tables from R1-test.json, checked line by line against R1.md."""
    lines = Path(report).read_text().splitlines()
    arms = {}
    for arm in TABLE_ARMS:
        record = result["arms"][arm]
        first = record["per_seed"]["s42"]
        means = {k: record["seed_means"][k] for k in MEANS}
        line = (
            f"| {arm} | {first['rows']} ({first['positives']}, {first['races']}) | "
            + " | ".join(f"{means[k]:.3f}" for k in MEANS)
            + " |"
        )
        if line not in lines:
            raise ValueError(f"Results table differs from R1.md: {line}")
        per_seed = {
            seed: {k: v[k] for k in ("threshold", "rows", "positives", "races")}
            | {k: v["point"][k] for k in MEANS}
            for seed, v in record["per_seed"].items()
        }
        arms[arm] = {
            "rows": first["rows"],
            "positives": first["positives"],
            "races": first["races"],
            "bootstrap_unit": first["bootstrap"]["unit"],
            "seed_means": means,
            "per_seed": per_seed,
        }
    steps = []
    for step in result["step_table"]:
        changes = [step[k] for k in ("f1_change", "auc_pr_change", "average_precision_change")]
        tail = " | ".join(f"{c:+.3f}" for c in changes) + " |"
        head = f"| {step['from']} → {step['to']} | "
        if not any(line.startswith(head) and line.endswith(tail) for line in lines):
            raise ValueError(f"Step table differs from R1.md: {head}{tail}")
        steps.append(step)
    return arms, steps


def export_r1(
    run_dir="runs/r1/test",
    result_path="reports/paper-replication/R1-test.json",
    report="reports/paper-replication/R1.md",
    freeze="reports/paper-replication/R1-freeze.json",
    v1_freeze="reports/test-v1-freeze.json",
    runs_dir="runs",
    processed="data/processed/v1",
    raw_laps="data/raw/v1/laps.parquet",
    events="data/raw/v1/events.json",
    output_dir="demo/r1",
    commit=None,
):
    """R0-R3L scores on all 11 test races and drivers, with position and raw lap time."""
    run_dir, out = Path(run_dir), Path(output_dir)
    commit = commit or code_commit(out)
    if (run_dir / "result.json").read_bytes() != Path(result_path).read_bytes():
        raise ValueError("The run directory is not the R1 test run in R1-test.json")
    result = json.loads(Path(result_path).read_text())
    if result["split"] != "test" or result["r1_freeze_sha256"] != _sha256(freeze):
        raise ValueError("Only the approved R1 test run of this freeze can be exported")
    limits = thresholds(result, freeze, v1_freeze, runs_dir)
    rows, paper = None, None
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_s{seed}"
            frame = pd.read_parquet(run_dir / score_file(name))
            frame = frame.sort_values(list(KEY), ignore_index=True)
            check_frame(frame, result["arms"][arm]["per_seed"][f"s{seed}"], limits[name], name)
            if arm == "R0":
                if rows is None:
                    rows = frame[list(KEY)].assign(y_next=frame.y.astype("int8"))
                elif not frame[list(KEY)].equals(rows[list(KEY)]):
                    raise ValueError(f"R0 keys differ between seeds: {name}")
                rows[name] = frame.score.astype("float32")
                continue
            if paper is None:
                paper = frame[list(KEY)].assign(y_paper=frame.y.astype("int8"))
            elif not frame[list(KEY)].equals(paper[list(KEY)]) or not frame.y.equals(paper.y_paper):
                raise ValueError(f"Paper-target keys or labels differ: {name}")
            paper[name] = frame.score.astype("float32")
    # The paper in-lap t is our next-lap change of row t-1: one set of red lines for all arms.
    in_laps = rows.loc[rows.y_next == 1, list(KEY)].assign(lap_number=lambda d: d.lap_number + 1)
    paper_in_laps = paper.loc[paper.y_paper == 1, list(KEY)]
    if len(paper_in_laps.merge(in_laps, on=list(KEY))) != len(paper_in_laps):
        raise ValueError("Paper in-laps are not next-lap changes of R0")
    rows = rows.merge(paper, on=list(KEY), how="left", validate="one_to_one")
    if len(rows) != len(paper) + result["targets"]["rows_dropped_without_lap_t_minus_1"]:
        raise ValueError("Paper-target rows are not the R0 rows minus those without lap t-1")
    rows["y_paper"] = rows.y_paper.astype("Int8")
    inputs = v1_inputs(processed, ["position"])
    if (inputs.position - inputs.position.round()).abs().max() > 1e-3:
        raise ValueError("Unscaled position is not a whole number")
    inputs["position"] = inputs.position.round().astype("int16")
    rows = rows.merge(inputs, on=list(KEY), how="left", validate="one_to_one")
    if rows.position.isna().any():
        raise ValueError("R0 test rows without v1 inputs")
    races = sorted(rows.race_id.unique())
    rows = rows.merge(lap_times(raw_laps, races), on=list(KEY), how="left", validate="one_to_one")
    models = [f"{arm}_s{seed}" for arm in ARMS for seed in SEEDS]
    columns = [*KEY, "y_next", "y_paper", "sc", "vsc", "special_tyre_rule", "position"]
    rows = rows[[*columns, "lap_time_s", *models]]
    rows["lap_number"] = rows.lap_number.astype("int16")
    arms, steps = tables(result, report)
    names = _event_names(events)
    metrics = {
        "test": {
            "races": races,
            "rows": len(rows),
            "in_laps": int(rows.y_next.sum()),
            "drivers": int(rows.driver_number.nunique()),
        },
        "thresholds": limits,
        "arms": arms,
        "steps": steps,
    }
    sources = (result_path, report, freeze, v1_freeze)
    meta = {
        "pack": "R1 paper-protocol comparison: the single R1 test run on 2025 rounds 13-24",
        "arms": list(ARMS),
        "models": models,
        "event_names": {race: names[race] for race in races},
        "source_sha256": {Path(p).name: _sha256(p) for p in sources}
        | {f: _sha256(run_dir / f) for f in map(score_file, models)},
        "inputs": "position unscaled from data/processed/v1 (preprocess.json, whole places); "
        "lap_time_s is LapTime of data/raw/v1/laps.parquet (non-generated laps, in-laps "
        "included, rounded to ms); sc and vsc from the v1 test rows",
        "score_lap": "R0 scores refer to lap_number + 1 (our next-lap change); R1-R3L scores "
        "refer to lap_number (the paper's in-lap)",
        "export_git_commit": commit,
    }
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "rows.parquet", index=False, compression="zstd")
    _dump(out / "metrics.json", metrics)
    meta["payload_sha256"] = {name: _sha256(out / name) for name in PAYLOAD}
    _dump(out / "metadata.json", meta)
    return meta


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(export_r1()["payload_sha256"], indent=2))


if __name__ == "__main__":
    main()
