import hashlib
import json

import pandas as pd
import pytest

from pitstop.demo_v2 import MODELS, export

RACES = ["2025_14_R", "2025_15_R"]
THRESHOLDS = {"traffic_logreg": 0.3, "focal_logreg": 0.2, "all_driver_logreg": 0.25}


def timing(matches=(), false=(), missed=()):
    """A U4-style alert_timing record; matches are (stop_lap, forecast_lap)."""
    errors = [f - s for s, f in matches]
    return {
        "alerts": len(matches) + len(false),
        "stops": len(matches) + len(missed),
        "detected": len(matches),
        "missed": len(missed),
        "false_alarms": len(false),
        "timely": sum(e in (-1, 0) for e in errors),
        "early": sum(e in (-2, -1) for e in errors),
        "late": sum(e == 1 for e in errors),
        "matches": [{"stop_lap": s, "forecast_lap": f, "error": f - s} for s, f in matches],
        "unmatched_forecast_laps": list(false),
        "missed_stop_laps": list(missed),
    }


def add(records):
    keys = ("alerts", "stops", "detected", "missed", "false_alarms", "timely", "early", "late")
    return {k: sum(r[k] for r in records) for k in keys}


def make_inputs(path):
    """Synthetic U4 run: stops on target laps 5 (race 1) and 8 (race 2)."""
    run = path / "run"
    run.mkdir()
    laps = pd.DataFrame([(r, "1", lap) for r in RACES for lap in range(1, 11)])
    laps.columns = ["race_id", "driver_number", "lap_number"]
    laps["target_lap"] = laps.lap_number + 1
    laps["y"] = (
        ((laps.race_id == RACES[0]) & (laps.target_lap == 5))
        | ((laps.race_id == RACES[1]) & (laps.target_lap == 8))
    ).astype("int8")
    laps["sc"] = laps.lap_number == 3
    laps["vsc"] = False
    laps["special_tyre_rule"] = laps.race_id == RACES[1]
    laps["split"] = "test"
    races = {
        "traffic_logreg": [timing([(5, 5)]), timing([(8, 9)], false=[3])],
        "focal_logreg": [timing([(5, 4)]), timing(missed=[8])],
        "all_driver_logreg": [timing(missed=[5]), timing([(8, 6)])],
        "constant": [timing(missed=[5], false=[2]), timing(missed=[8])],
    }
    models = {}
    for model in MODELS:
        frame = laps.copy()
        frame["score"] = laps.lap_number / 10
        frame.to_parquet(run / f"{model}.parquet")
        overall = {
            "average_precision": 0.5,
            "f1": 0.4,
            "confidence_intervals": {
                "average_precision": {"lower": 0.1, "upper": 0.9},
                "f1": {"lower": 0.0, "upper": 0.8},
            },
        }
        models[model] = {
            "alert_timing": add(races[model]),
            "groups": {"overall": overall},
            "races": {r: {"alert_timing": t} for r, t in zip(RACES, races[model], strict=True)},
        }
    freeze = {
        "models": {m: {"threshold": t} for m, t in THRESHOLDS.items()},
        "descriptive_only": {"constant": {"threshold": 0.1}},
    }
    (path / "freeze.json").write_text(json.dumps(freeze))
    interval = {"lower": -0.2, "upper": 0.4}
    comparison = {
        "outcome": "tie",
        "timely_rate": {
            "left_timely_rate": 0.5,
            "right_timely_rate": 0.5,
            "difference": 0.0,
            "interval": interval,
            "bootstrap": {"level": 0.975},
        },
    }
    result = {
        "block": "test",
        "freeze_sha256": hashlib.sha256((path / "freeze.json").read_bytes()).hexdigest(),
        "thresholds": THRESHOLDS | {"constant": 0.1},
        "eligibility": {
            "grid_entries": 2,
            "eligible_races": RACES,
            "scored_laps": 20,
            "labelled_changes": 2,
            "special_tyre_rule_races": [RACES[1]],
            "grid_entries_without_scored_laps": [],
        },
        "primary": {m: {"timely_rate": 0.5, "false_alarms_per_race": 0.5} for m in MODELS},
        "comparisons": {"traffic_logreg minus focal_logreg": comparison},
        "secondary": {"models": models},
        "leakage_audit": {"passed": True},
    }
    write_result(path, result)
    events = [{"race_id": r, "event_name": f"GP {r}"} for r in RACES]
    (path / "events.json").write_text(json.dumps(events))
    return result


def write_result(path, result):
    """U4 writes the same bytes to the run directory and to reports/."""
    text = json.dumps(result)
    (path / "result.json").write_text(text)
    (path / "run" / "result.json").write_text(text)


def run_export(path, out="pack"):
    return export(
        run_dir=path / "run",
        result_path=path / "result.json",
        freeze_path=path / "freeze.json",
        events=path / "events.json",
        output_dir=path / out,
        code_commit="abc123",
    )


def test_export_copies_values_and_episodes(tmp_path):
    make_inputs(tmp_path)
    meta = run_export(tmp_path)
    pack = tmp_path / "pack"
    episodes = pd.read_parquet(pack / "episodes.parquet")
    traffic = episodes[episodes.model == "traffic_logreg"]
    assert sorted(traffic["class"]) == ["false_alarm", "late", "timely"]
    assert traffic.loc[traffic["class"] == "late", "alert_lap"].item() == 8
    assert len(pd.read_parquet(pack / "predictions.parquet")) == 80
    thresholds = json.loads((pack / "thresholds.json").read_text())
    assert thresholds["constant"] == 0.1
    metrics = json.loads((pack / "metrics.json").read_text())
    assert metrics["comparisons"]["traffic_logreg minus focal_logreg"]["outcome"] == "tie"
    assert metrics["models"]["focal_logreg"]["races"][RACES[1]]["missed"] == 1
    assert meta["event_names"] == {r: f"GP {r}" for r in RACES}
    assert meta["export_git_commit"] == "abc123"


def test_export_is_byte_reproducible(tmp_path):
    make_inputs(tmp_path)
    run_export(tmp_path, "a")
    run_export(tmp_path, "b")
    for name in ("predictions.parquet", "episodes.parquet", "metrics.json", "metadata.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_totals_mismatch_fails(tmp_path):
    result = make_inputs(tmp_path)
    result["secondary"]["models"]["traffic_logreg"]["alert_timing"]["late"] += 1
    write_result(tmp_path, result)
    with pytest.raises(ValueError, match="Episode totals"):
        run_export(tmp_path)


def test_other_run_is_refused(tmp_path):
    make_inputs(tmp_path)
    (tmp_path / "run" / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="not the U4 test run"):
        run_export(tmp_path)
