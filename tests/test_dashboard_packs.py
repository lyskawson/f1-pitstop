import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from pitstop import dashboard_packs as packs
from pitstop.contracts import FEATURES

RACES = ["2025_14_R", "2025_15_R"]
DRIVERS = ["1", "44"]
LAPS = range(1, 11)
V1_RUNS = {
    "mlp_s42": "20260101T000000Z_mlp_s42_abcd1234",
    "logreg_s42": "20260101T000000Z_logreg_s42_abcd1234",
}
THRESHOLD = 0.5
TIMING = {
    "stops": 2,
    "alerts": 2,
    "detected": 2,
    "timely": 2,
    "early": 0,
    "late": 0,
    "missed": 0,
    "false_alarms": 0,
    "false_alarms_per_race": 0.0,
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_inputs(root):
    """Two test races, two drivers, a change on lap 5; every model alarms only on lap 4."""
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
    rows["score"] = np.where(rows.lap_number == 4, 0.9, 0.1)
    processed = root / "processed"
    processed.mkdir()
    rows[
        [
            "row_id",
            "race_id",
            "driver_number",
            "lap_number",
            "split",
            "y",
            "sc",
            "vsc",
            "special_tyre_rule",
        ]
    ].to_parquet(processed / "samples.parquet")
    columns = ["tyre_age", "stint_deg"]
    scaling = {"columns": columns, "mean": [10.0, 0.5], "scale": [5.0, 0.25]}
    _write(processed / "preprocess.json", {"scaling": scaling})
    x = np.zeros((len(rows), len(FEATURES)), dtype="float32")
    x[:, FEATURES.index("tyre_age")] = (rows.lap_number - 10.0) / 5.0
    x[:, FEATURES.index("stint_deg")] = (rows.lap_number * 0.1 - 0.5) / 0.25
    np.savez(processed / "tabular.npz", row_id=rows.row_id.to_numpy(), X=x)
    _write(root / "events.json", [{"race_id": r, "event_name": f"GP {r}"} for r in RACES])
    return rows


def make_exp1(root, rows):
    runs, freeze, reported, measures = root / "runs", {}, [], {}
    y, score = rows.y.to_numpy(), rows.score.to_numpy()
    alarms = score >= THRESHOLD
    for name, run_id in V1_RUNS.items():
        folder = runs / run_id
        folder.mkdir(parents=True)
        frame = rows.assign(run_id=run_id, target_lap=rows.lap_number + 1)
        frame.drop(columns="row_id").to_parquet(folder / "predictions.parquet")
        (folder / "config.yaml").write_text(f"model: {name}\n")
        _write(folder / "threshold.json", {"threshold": THRESHOLD})
        group = {
            "average_precision": average_precision_score(y, score),
            "n_samples": len(rows),
            "n_positives": int(y.sum()),
            "precision": (y & alarms).sum() / alarms.sum(),
            "recall": (y & alarms).sum() / y.sum(),
            "f1": 1.0,
            "prevalence": y.mean(),
            "threshold": THRESHOLD,
            "confidence_intervals": {"average_precision": {"lower": 0.9, "upper": 1.0}},
            "events": {"1": {"f1": 1.0, "false_alarms_per_race": 0.0}, "2": {"f1": 1.0}},
        }
        _write(folder / "metrics.json", {"splits": {"test": {"overall": group}}})
        freeze[run_id] = {f: _sha(folder / f) for f in ("config.yaml", "threshold.json")}
        freeze[run_id]["metrics.json"] = "before the test"
        model, seed = name.split("_s")
        reported.append(
            {
                "model": model,
                "seed": int(seed),
                "average_precision": group["average_precision"],
                "f1": 1.0,
                "event_k1_f1": 1.0,
                "event_k1_false_alarms_per_race": 0.0,
            }
        )
    timing = TIMING | {"stops": 4, "alerts": 4, "detected": 4, "timely": 4}
    measures["v1 all_drivers mlp_s42"] = {"timing": timing}
    _write(root / "freeze.json", {"runs": freeze})
    _write(root / "test-v1.json", {"runs": reported})
    return measures


def make_exp2(root, rows):
    run_dir = root / "n2test"
    run_dir.mkdir()
    verstappen = rows[rows.driver_number == "1"].drop(columns="row_id")
    measures, thresholds, frozen = {}, {}, {}
    summary = {"average_precision": 0.5, "average_precision_95": [0.4, 0.6], "f1": 0.4}
    for stage in ("stage_a", "stage_b", "v1"):
        thresholds[stage] = {}
        for name in packs.NETWORKS:
            measures[f"{stage} verstappen {name}"] = {"summary": summary, "timing": TIMING}
            if stage != "v1":
                verstappen.to_parquet(run_dir / f"{stage}-verstappen-{name}.parquet")
                thresholds[stage][name] = THRESHOLD
    for stage in ("stage_a", "stage_b"):
        frozen[stage] = {n: {"threshold": THRESHOLD} for n in packs.NETWORKS}
        _write(root / f"{stage}-freeze.json", {"models": frozen[stage]})
    result = {
        "split": "test",
        "races": RACES,
        "rows": {"verstappen": len(verstappen)},
        "thresholds": thresholds,
        "d8_leakage_alarm": {"required": False},
        "measures": measures,
        "verstappen_comparisons": {
            "mlp_s42 stage_b minus v1": {
                "outcome": "failure",
                "timely_rate": {
                    "difference": 0.0,
                    "interval": {"lower": 0.0, "upper": 0.0},
                    "left_timely_rate": 1.0,
                    "right_timely_rate": 1.0,
                },
                "candidate_false_alarms_per_race": 0.0,
            }
        },
    }
    _write(run_dir / "result.json", result)
    (root / "N2-test.json").write_bytes((run_dir / "result.json").read_bytes())
    labels = {"v1": "v1", "stage_a": "Stage A", "stage_b": "Stage B"}
    table = [
        f"| {f} | {s} | 0.500 | 0.400 | 1.000 | 0.00 |"
        for f in ("mlp", "gru", "tcn")
        for s in labels.values()
    ]
    (root / "N2.md").write_text("\n".join(table) + "\n")
    return run_dir, measures


@pytest.fixture
def inputs(tmp_path):
    rows = make_inputs(tmp_path)
    run_dir, _ = make_exp2(tmp_path, rows)
    v1_measures = make_exp1(tmp_path, rows)
    result = json.loads((tmp_path / "N2-test.json").read_text())
    result["measures"] |= v1_measures
    for path in (tmp_path / "N2-test.json", run_dir / "result.json"):
        _write(path, result)
    return tmp_path


def exp1(root, out="exp1"):
    return packs.export_exp1(
        runs_dir=root / "runs",
        freeze=root / "freeze.json",
        report=root / "test-v1.json",
        n2_test=root / "N2-test.json",
        processed=root / "processed",
        events=root / "events.json",
        output_dir=root / out,
        commit="test",
    )


def exp2(root, out="exp2"):
    return packs.export_exp2(
        run_dir=root / "n2test",
        result_path=root / "N2-test.json",
        n2_report=root / "N2.md",
        n2a_freeze=root / "stage_a-freeze.json",
        n2b_freeze=root / "stage_b-freeze.json",
        processed=root / "processed",
        events=root / "events.json",
        output_dir=root / out,
        commit="test",
    )


def test_exp1_pack_totals_and_hashes(inputs):
    meta = exp1(inputs)
    out = inputs / "exp1"
    assert meta["payload_sha256"] == {n: _sha(out / n) for n in packs.PAYLOAD}
    assert json.loads((out / "metadata.json").read_text()) == meta
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["test"] == {"races": RACES, "rows": 40, "changes": 4, "drivers": 2}
    record = metrics["runs"]["mlp_s42"]
    assert record["timing"]["timely"] == 4 and record["timing_checked_against"] == "N2-test.json"
    assert metrics["runs"]["logreg_s42"]["timing_checked_against"] is None
    rows = pd.read_parquet(out / "rows.parquet")
    assert list(rows.tyre_age[:3]) == [1, 2, 3]
    assert rows.stint_deg[2] == pytest.approx(0.3)
    episodes = pd.read_parquet(out / "episodes.parquet")
    assert set(episodes["class"]) == {"timely"} and set(episodes.forecast_lap) == {5}


def test_exp1_is_reproducible(inputs):
    first = exp1(inputs, "a")
    assert exp1(inputs, "b")["payload_sha256"] == first["payload_sha256"]


def test_exp1_refuses_changed_frozen_file(inputs):
    (inputs / "runs" / V1_RUNS["mlp_s42"] / "config.yaml").write_text("changed\n")
    with pytest.raises(ValueError, match="differs from the freeze"):
        exp1(inputs)


def test_exp1_refuses_scores_that_do_not_reproduce_metrics(inputs):
    path = inputs / "runs" / V1_RUNS["logreg_s42"] / "predictions.parquet"
    frame = pd.read_parquet(path)
    frame["score"] = 1 - frame.score
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="do not reproduce metrics.json"):
        exp1(inputs)


def test_exp1_refuses_totals_that_differ_from_n2(inputs):
    path = inputs / "N2-test.json"
    result = json.loads(path.read_text())
    result["measures"]["v1 all_drivers mlp_s42"]["timing"]["false_alarms"] = 1
    _write(path, result)
    with pytest.raises(ValueError, match="Episode totals"):
        exp1(inputs)


def test_exp2_pack_totals_and_hashes(inputs):
    meta = exp2(inputs)
    out = inputs / "exp2"
    assert meta["payload_sha256"] == {n: _sha(out / n) for n in packs.PAYLOAD}
    assert meta["source_sha256"]["N2-test.json"] == _sha(inputs / "N2-test.json")
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(metrics["models"]) == 18 and metrics["test"]["changes"] == 2
    record = metrics["models"]["B_gru_s43"]
    assert {k: record["timing"][k] for k in TIMING} == TIMING
    assert record["races"][RACES[0]]["timely"] == 1
    assert len(metrics["start_table"]) == 9
    assert metrics["comparisons"]["mlp_s42 stage_b minus v1"]["outcome"] == "failure"
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) == 20 and {"tyre_age", "stint_deg", "A_mlp_s42"} <= set(rows.columns)


def test_exp2_refuses_another_run(inputs):
    _write(inputs / "n2test" / "result.json", {"split": "test"})
    with pytest.raises(ValueError, match="not the N2 test run"):
        exp2(inputs)


def test_exp2_refuses_threshold_off_the_freeze(inputs):
    _write(
        inputs / "stage_b-freeze.json", {"models": {n: {"threshold": 0.4} for n in packs.NETWORKS}}
    )
    with pytest.raises(ValueError, match="stage_b freeze"):
        exp2(inputs)


def test_exp2_refuses_totals_that_differ_from_the_report(inputs):
    for path in (inputs / "N2-test.json", inputs / "n2test" / "result.json"):
        result = json.loads(path.read_text())
        result["measures"]["stage_a verstappen tcn_s44"]["timing"] = TIMING | {"late": 1}
        _write(path, result)
    with pytest.raises(ValueError, match="Episode totals"):
        exp2(inputs)


def test_exp2_refuses_a_start_table_off_n2_md(inputs):
    (inputs / "N2.md").write_text("| mlp | v1 | 0.501 | 0.400 | 1.000 | 0.00 |\n")
    with pytest.raises(ValueError, match="differ from N2.md"):
        exp2(inputs)
