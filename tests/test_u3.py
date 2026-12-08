import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from pitstop import u3
from pitstop.ingest import write_json
from pitstop.s2_data import digest
from pitstop.u3_metrics import (
    false_alarms_per_race,
    outcome,
    paired_timely_bootstrap,
    race_timing,
    timely_rate,
    unresolved_visits,
)


def _frame(race, laps, stops, alarms, score_on=0.9):
    """One car's scored laps: `stops` are labelled laps t, `alarms` laps with a high score."""
    return pd.DataFrame(
        {
            "race_id": race,
            "driver_number": "1",
            "lap_number": laps,
            "y": [int(lap in stops) for lap in laps],
            "score": [score_on if lap in alarms else 0.1 for lap in laps],
        }
    )


def test_timely_rate_uses_one_to_one_matching_offsets():
    # Stop on lap 11 (label at t=10). Forecasts: lap 11 (on time) and lap 20 (false alarm).
    a = _frame("2024_01_R", range(1, 30), {10}, {10, 19})
    # Stop on lap 16: forecast lap 14 is two laps early, so detected but not timely.
    b = _frame("2024_02_R", range(1, 30), {15}, {13})
    races, counts = race_timing(pd.concat([a, b]), 0.5)
    assert races == ["2024_01_R", "2024_02_R"]
    assert counts.tolist() == [[1, 1, 2, 1], [0, 1, 1, 0]]  # timely, stops, alerts, false
    assert timely_rate(counts) == 0.5
    assert false_alarms_per_race(counts) == 0.5
    assert timely_rate(np.zeros((1, 4), dtype=int)) is None


def test_paired_timely_bootstrap_omits_and_counts_zero_change_draws():
    left = pd.concat(
        [_frame("2024_01_R", range(1, 20), {5}, {5}), _frame("2024_02_R", range(1, 20), set(), {})]
    )
    right = left.assign(score=0.1)
    result = paired_timely_bootstrap(left, right, 0.5, 0.5, draws=200, seed=42, level=0.975)
    draws = np.random.default_rng(42).integers(2, size=(200, 2))
    zero = int((draws == 1).all(axis=1).sum())
    assert zero > 0
    assert result["bootstrap"]["omitted_zero_change_draws"] == zero
    assert result["difference"] == 1.0
    assert result["interval"] == {"lower": 1.0, "upper": 1.0}

    shifted = right.assign(y=0)
    with pytest.raises(ValueError, match="identical races and labelled changes"):
        paired_timely_bootstrap(left, shifted, 0.5, 0.5, draws=10, seed=42, level=0.975)

    none = paired_timely_bootstrap(
        left.assign(y=0), right.assign(y=0), 0.5, 0.5, draws=10, seed=42, level=0.975
    )
    assert none["interval"] is None and none["bootstrap"]["omitted_zero_change_draws"] == 10


def test_paired_interval_level_is_configurable():
    races = [
        _frame(f"2024_{i:02d}_R", range(1, 20), {5}, {5} if i % 2 else set()) for i in range(1, 9)
    ]
    left = pd.concat(races)
    right = left.assign(score=0.1)
    wide = paired_timely_bootstrap(left, right, 0.5, 0.5, draws=500, seed=1, level=0.975)
    narrow = paired_timely_bootstrap(left, right, 0.5, 0.5, draws=500, seed=1, level=0.5)
    assert wide["interval"]["lower"] <= narrow["interval"]["lower"]
    assert wide["interval"]["upper"] >= narrow["interval"]["upper"]


@pytest.mark.parametrize(
    ("interval", "false_alarms", "alarm", "expected"),
    [
        ({"lower": 0.01, "upper": 0.3}, 0.5, False, "success"),
        ({"lower": 0.0, "upper": 0.3}, 0.5, False, "tie"),  # an exact zero bound is a tie
        ({"lower": -0.3, "upper": 0.0}, 0.2, False, "tie"),
        ({"lower": -0.3, "upper": -0.01}, 0.2, False, "failure"),
        ({"lower": 0.01, "upper": 0.3}, 0.51, False, "failure"),  # above the limit
        ({"lower": 0.01, "upper": 0.3}, 0.2, True, "halt"),  # D8 first
        (None, 0.2, False, "undefined"),
        (None, 0.6, False, "failure"),
    ],
)
def test_outcome_rules_at_their_boundaries(interval, false_alarms, alarm, expected):
    assert outcome({"interval": interval}, false_alarms, 0.5, alarm) == expected


def test_unresolved_visits_count_broken_runs_and_nearby_alerts():
    # Lap 6 is omitted (unresolved visit on in-lap 7); alarms at 4-5 and 7 form a broken run.
    frame = _frame("2024_01_R", [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14], set(), {4, 5, 7, 13})
    evidence = pd.DataFrame(
        {
            "race_id": "2024_01_R",
            "driver_number": "1",
            "lap_number": [5, 6, 7],
            "y": pd.array([0, pd.NA, 0], dtype="Int8"),
            "reason_code": ["no_pit_entry", "unconfirmed_continuous_tyres", "no_pit_entry"],
        }
    )
    visits = pd.DataFrame(
        {
            "race_id": ["2024_01_R", "2024_01_R"],
            "driver_number": ["1", "1"],
            "in_lap": [7, 12],
            "reason_code": ["unconfirmed_continuous_tyres", "compound_change"],
            "confirmed": [False, True],
        }
    )
    result = unresolved_visits(evidence, visits, {"m": frame}, {"m": 0.5})
    assert result["unresolved_visits"] == 1 and result["omitted_rows"] == 1
    assert result["unresolved_by_reason"] == {"unconfirmed_continuous_tyres": 1}
    # Emissions at 4 (forecast 5, near 7) and 7 (forecast 8, near 7); 13 is far away.
    assert result["models"]["m"] == {"broken_alert_runs": 1, "alerts_near_visit": 2}


# Approval, lock and freeze refusals ---------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    config = u3.load_config()
    monkeypatch.setattr(u3, "ROOT", tmp_path)
    write_json(tmp_path / "freeze.json", {"protocol": {}})
    config["freeze"] = "freeze.json"
    config["paths"] = config["paths"] | {
        "runs": "runs/u3",
        "test_marker": "runs/u3/test.started.json",
    }
    return tmp_path, config


def _git_state(monkeypatch, tracked=True, clean=True):
    def fake(*args):
        code = 0
        if args[0] == "ls-files":
            code = 0 if tracked else 1
        if args[0] == "diff":
            code = 0 if clean else 1
        return subprocess.CompletedProcess(args, code, "", "")

    monkeypatch.setattr(u3, "_git", fake)


def _approval(root, **changes):
    record = {"block": "test", "reference": "Team approval, 2026-12-09", "freeze_sha256": None}
    record["freeze_sha256"] = digest(root / "freeze.json")
    write_json(root / "approval.json", record | changes)
    return "approval.json"


def test_approval_refusals(repo, monkeypatch):
    root, config = repo
    _git_state(monkeypatch)
    with pytest.raises(ValueError, match="requires --approval"):
        u3.preconditions(config, "test", None)
    path = _approval(root)
    assert u3.preconditions(config, "test", path)["reference"] == "Team approval, 2026-12-09"
    for changes, message in (
        ({"reference": "  "}, "non-empty human reference"),
        ({"block": "historical"}, "non-empty human reference"),
        ({"freeze_sha256": "0" * 64}, "different U2-freeze"),
    ):
        with pytest.raises(ValueError, match=message):
            u3.preconditions(config, "test", _approval(root, **changes))
    _git_state(monkeypatch, tracked=False)
    with pytest.raises(ValueError, match="not tracked"):
        u3.preconditions(config, "test", _approval(root))
    _git_state(monkeypatch, clean=False)
    with pytest.raises(ValueError, match="differs from the committed"):
        u3.preconditions(config, "test", _approval(root))
    with pytest.raises(ValueError, match="only applies to the test block"):
        u3.preconditions(config, "selection", "approval.json")


def test_test_run_lock_is_single_use(repo):
    root, config = repo
    marker = u3.claim_test_run(config, {"reference": "x"})
    assert json.loads(marker.read_text())["approval"] == {"reference": "x"}
    with pytest.raises(FileExistsError, match="runs only once"):
        u3.claim_test_run(config, {"reference": "x"})
    marker.unlink()
    (root / "runs/u3/test").mkdir()
    with pytest.raises(FileExistsError, match="runs only once"):
        u3.claim_test_run(config, {"reference": "x"})


def _forbid(monkeypatch, *names):
    calls = []
    for name in names:

        def fake(*args, _name=name, **kwargs):
            calls.append(_name)
            raise AssertionError(f"{_name} must not run")

        monkeypatch.setattr(u3, name, fake)
    return calls


def test_test_block_without_approval_reads_no_data_and_loads_no_model(repo, monkeypatch):
    _, config = repo
    calls = _forbid(monkeypatch, "freeze_check", "build_block", "block_race_list", "score_models")
    for action in (u3.score, u3.check):
        with pytest.raises(ValueError, match="requires --approval"):
            action(config, "test", None)
    assert calls == []


def test_test_block_records_eligibility_before_any_model_loads(repo, monkeypatch):
    root, config = repo
    _git_state(monkeypatch)
    path = _approval(root)
    eligibility = {"eligible_races": ["2025_13_R"], "scored_laps": 3, "labelled_changes": 1}
    monkeypatch.setattr(u3, "freeze_check", lambda config: ({}, {}))
    monkeypatch.setattr(u3, "block_race_list", lambda s2_config, block: ["2025_13_R"])
    monkeypatch.setattr(u3, "cutoff_audit", lambda built, settings: {})
    monkeypatch.setattr(u3, "matrices", lambda *a: {})
    seen = {}

    class Stop(Exception):
        pass

    def score_models(*args):
        seen.update(json.loads((root / config["paths"]["test_marker"]).read_text()))
        raise Stop

    monkeypatch.setattr(u3, "score_models", score_models)
    rows = pd.DataFrame(columns=u3.METADATA)
    monkeypatch.setattr(u3, "build_block", lambda *a: {"eligibility": eligibility, "rows": rows})
    with pytest.raises(Stop):
        u3.score(config, "test", path)
    assert seen["eligibility"]["scored_laps"] == 3
    assert seen["eligibility"]["recorded_before_model_load"] is True
    assert seen["approval"]["file"] == "approval.json"
    # The marker survives the failed run, so the block cannot be scored again.
    with pytest.raises(FileExistsError, match="runs only once"):
        u3.score(config, "test", path)
    with pytest.raises(FileExistsError, match="runs only once"):
        u3.check(config, "test", path)


def test_freeze_mismatch_is_refused(repo):
    root, _ = repo
    folder = root / "runs/frozen/m"
    folder.mkdir(parents=True)
    processed = root / "processed/b"
    processed.mkdir(parents=True)
    write_json(folder / "config.json", {"bundle": "b"})
    write_json(folder / "threshold.json", {"threshold": 0.2, "chosen_on": "selection"})
    (folder / "model.pkl").write_bytes(b"weights")
    write_json(folder.parent / "models.json", {})
    write_json(root / "processed/inputs.json", {})
    write_json(processed / "preprocess.json", {"scaling": {}})
    (processed / "samples.parquet").write_bytes(b"rows")
    bundle = {
        "bundle": "b",
        "processed_dir": "processed",
        "files_sha256": {"b/samples.parquet": digest(processed / "samples.parquet")},
        "scaler_sha256": digest(processed / "preprocess.json"),
        "scaler": {"scaling": {}},
    }
    model = {
        "model_dir": "runs/frozen/m",
        "threshold": 0.2,
        "config": {"bundle": "b"},
        "files_sha256": {
            name: digest(folder / name) for name in ("config.json", "threshold.json", "model.pkl")
        },
        "models_record_sha256": digest(folder.parent / "models.json"),
        "inputs_record_sha256": digest(root / "processed/inputs.json"),
        "input_bundle": bundle,
    }
    u3._check_model("m", model)
    for broken, message in (
        (model | {"threshold": 0.21}, "threshold"),
        (model | {"config": {"bundle": "c"}}, "config"),
        (model | {"input_bundle": bundle | {"scaler": {"scaling": {"x": 1}}}}, "scaler contents"),
    ):
        with pytest.raises(ValueError, match=message):
            u3._check_model("m", broken)
    (folder / "model.pkl").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="Freeze mismatch for m"):
        u3._check_model("m", model)

    write_json(root / "protocol.md", {"text": "agreed"})
    write_json(root / "freeze.json", {"protocol": {"path": "protocol.md", "sha256": "0" * 64}})
    config = {"freeze": "freeze.json"}
    with pytest.raises(ValueError, match="the agreed protocol"):
        u3.freeze_check(config)


def test_u3_config_matches_the_freeze_names():
    config = u3.load_config()
    freeze = json.loads((u3.ROOT / config["freeze"]).read_text())
    assert config["candidate"] == "traffic_logreg"
    assert [" minus ".join(pair) for pair in config["comparisons"]] == [
        c["name"] for c in freeze["comparisons"]
    ]
    assert "traffic_logreg" not in config["blocks"]["historical"]["models"]
    assert config["blocks"]["test"]["race_block"] == "locked"
    assert freeze["test_block"]["races"] == u3.test_races()
