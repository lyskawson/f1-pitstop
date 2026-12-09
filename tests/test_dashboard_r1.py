import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pitstop import dashboard_r1 as r1pack
from pitstop.contracts import FEATURES

RACES = ["2025_14_R", "2025_15_R"]
DRIVERS = ["1", "44"]
LAPS = range(1, 11)
THRESHOLD = 0.5
MEANS = r1pack.MEANS


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_inputs(root):
    """Two races, two drivers, ten laps; the in-lap is lap 5 (our change label on lap 4)."""
    rows = pd.DataFrame(
        [(r, d, lap) for r in RACES for d in DRIVERS for lap in LAPS],
        columns=["race_id", "driver_number", "lap_number"],
    )
    rows["row_id"] = range(len(rows))
    rows["split"] = "test"
    rows["y"] = (rows.lap_number == 4).astype("int8")
    rows["sc"] = rows.lap_number == 7
    rows["vsc"] = False
    rows["special_tyre_rule"] = False
    processed = root / "processed"
    processed.mkdir()
    rows.to_parquet(processed / "samples.parquet")
    scaling = {"columns": ["position"], "mean": [10.0], "scale": [5.0]}
    _write(processed / "preprocess.json", {"scaling": scaling})
    x = np.zeros((len(rows), len(FEATURES)), dtype="float32")
    x[:, FEATURES.index("position")] = (np.where(rows.lap_number == 5, 8, 3) - 10.0) / 5.0
    np.savez(processed / "tabular.npz", row_id=rows.row_id.to_numpy(), X=x)
    laps = pd.DataFrame(
        {
            "race_id": rows.race_id,
            "DriverNumber": rows.driver_number,
            "LapNumber": rows.lap_number,
            "LapTime": np.where(rows.lap_number == 5, 100.0, 80.0),
            "FastF1Generated": False,
        }
    )
    laps.to_parquet(root / "laps.parquet")
    _write(root / "events.json", [{"race_id": r, "event_name": f"GP {r}"} for r in RACES])
    return rows


def record(rows, positives, races=2, unit="race"):
    return {
        "threshold": THRESHOLD,
        "rows": rows,
        "positives": positives,
        "races": races,
        "point": dict.fromkeys(MEANS, 1.0),
        "bootstrap": {"unit": unit},
    }


def make_runs(root, rows):
    """Saved R0-R3L test scores, frozen thresholds, R1-test.json and matching R1.md lines."""
    runs, run_dir = root / "runs", root / "runs" / "r1" / "test"
    run_dir.mkdir(parents=True)
    keys = ["race_id", "driver_number", "lap_number"]
    v1_freeze, models = {}, {}
    for seed in r1pack.SEEDS:
        run_id = f"20260101T000000Z_gru_s{seed}_abcd1234"
        folder = runs / run_id
        _write(folder / "threshold.json", {"threshold": THRESHOLD})
        v1_freeze[run_id] = {"threshold.json": _sha(folder / "threshold.json")}
        r0 = rows[[*keys, "split", "y"]].assign(score=np.where(rows.lap_number == 4, 0.9, 0.1))
        r0.to_parquet(run_dir / f"R0-s{seed}.parquet")
        paper = rows[rows.lap_number > 1][[*keys, "split"]]
        paper = paper.assign(
            y=(paper.lap_number == 5).astype("int8"),
            score=np.where(paper.lap_number == 5, 0.9, 0.1),
        )
        for arm in r1pack.PAPER_ARMS:
            paper.to_parquet(run_dir / f"{arm}-s{seed}.parquet")
            fit = runs / "r1" / "fits" / arm / f"s{seed}"
            _write(fit / "threshold.json", {"threshold": THRESHOLD})
            models[f"{arm}_s{seed}"] = {
                "model_dir": f"runs/r1/fits/{arm}/s{seed}",
                "threshold": THRESHOLD,
                "files_sha256": {"threshold.json": _sha(fit / "threshold.json")},
            }
    _write(root / "test-v1-freeze.json", {"runs": v1_freeze})
    _write(root / "R1-freeze.json", {"models": models})
    sizes = {arm: (len(paper), 4) for arm in r1pack.PAPER_ARMS} | {"R0": (len(rows), 4)}
    arms = {}
    for arm in r1pack.TABLE_ARMS:
        n, positives = sizes.get(arm, (30, 3))
        races, unit = (2, "race") if arm != "R4" else (5, "row")
        per_seed = {f"s{s}": record(n, positives, races, unit) for s in r1pack.SEEDS}
        arms[arm] = {"per_seed": per_seed, "seed_means": dict.fromkeys(MEANS, 1.0)}
    steps = [
        {
            "from": a,
            "to": b,
            "f1_change": 0.0,
            "auc_pr_change": 0.0,
            "average_precision_change": 0.0,
        }
        for a, b in [("R0", "R1"), ("R1", "R1L"), ("R1", "R2"), ("R2", "R3"), ("R3", "R3L")]
    ]
    result = {
        "split": "test",
        "r1_freeze_sha256": _sha(root / "R1-freeze.json"),
        "targets": {"rows_dropped_without_lap_t_minus_1": len(rows) - len(paper)},
        "arms": arms,
        "step_table": steps,
    }
    _write(run_dir / "result.json", result)
    (root / "R1-test.json").write_bytes((run_dir / "result.json").read_bytes())
    lines = [
        f"| {arm} | {sizes.get(arm, (30, 3))[0]} ({sizes.get(arm, (30, 3))[1]}, "
        f"{2 if arm != 'R4' else 5}) | " + " | ".join(["1.000"] * len(MEANS)) + " |"
        for arm in r1pack.TABLE_ARMS
    ]
    lines += [f"| {s['from']} → {s['to']} | x | +0.000 | +0.000 | +0.000 |" for s in steps]
    (root / "R1.md").write_text("\n".join(lines) + "\n")


@pytest.fixture
def inputs(tmp_path):
    make_runs(tmp_path, make_inputs(tmp_path))
    return tmp_path


def export(root, out="r1"):
    return r1pack.export_r1(
        run_dir=root / "runs" / "r1" / "test",
        result_path=root / "R1-test.json",
        report=root / "R1.md",
        freeze=root / "R1-freeze.json",
        v1_freeze=root / "test-v1-freeze.json",
        runs_dir=root / "runs",
        processed=root / "processed",
        raw_laps=root / "laps.parquet",
        events=root / "events.json",
        output_dir=root / out,
        commit="test",
    )


def test_pack_totals_inputs_and_hashes(inputs):
    meta = export(inputs)
    out = inputs / "r1"
    for name in r1pack.PAYLOAD:
        assert meta["payload_sha256"][name] == _sha(out / name)
    rows = pd.read_parquet(out / "rows.parquet")
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(rows) == 40 and metrics["test"]["in_laps"] == 4
    assert rows.y_paper.isna().sum() == 4  # lap 1 has no lap t-1
    assert set(meta["models"]) <= set(rows.columns) and "R4_s42" not in rows.columns
    in_lap = rows[rows.lap_number == 5].iloc[0]
    assert in_lap.position == 8 and in_lap.lap_time_s == pytest.approx(100.0)
    assert metrics["thresholds"]["R3L_s44"] == THRESHOLD
    assert metrics["arms"]["R4"]["bootstrap_unit"] == "row"
    assert len(metrics["steps"]) == 5
    assert "R1-s42.parquet" in meta["source_sha256"]


def test_export_is_reproducible(inputs):
    first, second = export(inputs, "a"), export(inputs, "b")
    assert first["payload_sha256"] == second["payload_sha256"]


def test_refuses_another_run(inputs):
    path = inputs / "R1-test.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="not the R1 test run"):
        export(inputs)


def test_refuses_threshold_file_off_the_freeze(inputs):
    _write(inputs / "runs" / "r1" / "fits" / "R2" / "s43" / "threshold.json", {"threshold": 0.4})
    with pytest.raises(ValueError, match="R1 freeze"):
        export(inputs)


def test_refuses_counts_that_differ_from_the_report(inputs):
    path = inputs / "runs" / "r1" / "test" / "R1L-s42.parquet"
    frame = pd.read_parquet(path)
    frame.iloc[1:].to_parquet(path)
    with pytest.raises(ValueError, match="differ from R1-test.json: R1L_s42"):
        export(inputs)


def test_refuses_tables_off_r1_md(inputs):
    path = inputs / "R1.md"
    path.write_text(path.read_text().replace("| R3 → R3L | x | +0.000", "| R3 → R3L | x | +0.100"))
    with pytest.raises(ValueError, match="Step table differs"):
        export(inputs)
