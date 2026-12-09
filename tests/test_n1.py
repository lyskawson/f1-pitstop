import json
import subprocess

import numpy as np
import pandas as pd
import pytest
import yaml

from pitstop import n1, u3
from pitstop.ingest import ROOT, write_json
from pitstop.s2_data import digest
from pitstop.s3_data import BUNDLES

# Windows ------------------------------------------------------------------------------------


def _rows(race, driver, laps):
    return pd.DataFrame({"race_id": race, "driver_number": driver, "lap_number": laps})


def test_windows_stop_at_gaps_and_boundaries_and_end_at_the_tabular_row():
    rows = pd.concat(
        [
            _rows("2024_01_R", "1", [1, 2, 3, 5, 6]),  # lap 4 is an omitted row
            _rows("2024_01_R", "11", [1, 2, 3]),
            _rows("2024_02_R", "1", [1, 2]),
        ],
        ignore_index=True,
    )
    x = np.arange(len(rows) * 2, dtype="float32").reshape(-1, 2) + 1
    sources = n1.window_sources(rows, 4)
    windows = n1.build_windows(x, sources)
    assert windows.shape == (len(rows), 4, 3)
    assert sources[2].tolist() == [-1, 0, 1, 2]
    assert sources[4].tolist() == [-1, -1, 3, 4]  # lap 6 sees laps 5, 6 only
    assert sources[5].tolist() == [-1, -1, -1, 5]  # another car starts fresh
    assert sources[9].tolist() == [-1, -1, 8, 9]  # another race starts fresh
    assert windows[4, :, -1].tolist() == [1, 1, 0, 0]
    assert not windows[4, :2, :-1].any()
    np.testing.assert_array_equal(windows[:, -1, :-1], x)
    check = n1.check_windows(rows, x, sources, windows)
    assert check == {"windows": 10, "full": 0, "padded": 10, "padded_after_a_missing_row": 2}


def test_window_check_refuses_future_or_foreign_steps():
    rows = _rows("2024_01_R", "1", [1, 2, 3])
    x = np.ones((3, 2), dtype="float32")
    sources = n1.window_sources(rows, 2)
    windows = n1.build_windows(x, sources)
    future = sources.copy()
    future[1, 0] = 2  # lap 3 inside the window of lap 2
    with pytest.raises(ValueError, match="expected earlier lap"):
        n1.check_windows(rows, x, future, n1.build_windows(x, future))
    with pytest.raises(ValueError, match="last step"):
        n1.check_windows(rows, x + 1, sources, windows)
    other = pd.concat([rows, _rows("2024_02_R", "1", [4])], ignore_index=True)
    x4 = np.ones((4, 2), dtype="float32")
    foreign = n1.window_sources(other, 2)
    foreign[3, 0] = 2  # a lap of another race
    with pytest.raises(ValueError, match="race_id boundary"):
        n1.check_windows(other, x4, foreign, n1.build_windows(x4, foreign))


# Configs ------------------------------------------------------------------------------------


def test_models_are_the_v1_configs_with_only_the_input_size_changed():
    config = n1.load_config()
    names = n1.model_names(config)
    assert names == [
        *(f"{family}_s{seed}" for family in n1.NETWORKS for seed in (42, 43, 44)),
        "logreg",
        "lightgbm",
        "constant",
    ]
    width = len(BUNDLES["traffic17"])
    for name in names:
        family = name.partition("_s")[0]
        v1 = yaml.safe_load((ROOT / f"configs/{family}.yaml").read_text())
        model = n1.resolved_config(config, name)
        assert model.pop("name") == name and model.pop("bundle") == "traffic17"
        if family in n1.NETWORKS:
            assert model["seed"] == int(name[-2:])
            sequence = family != "mlp"
            assert model["architecture"].pop("input_size") == width + sequence
            del v1["architecture"]["input_size"], model["seed"], v1["seed"]
        for key in ("data", "output_dir"):
            del v1[key]
        assert model == v1


def test_freeze_rules_are_the_agreed_u1_values():
    rules = n1._rules(n1.load_config())
    assert rules["primary_measure"]["false_alarm_limit_per_eligible_race"] == 0.5
    assert rules["interval"]["level"] == 0.975
    assert (rules["bootstrap"]["draws"], rules["bootstrap"]["seed"]) == (1000, 42)


# Seed summary -------------------------------------------------------------------------------


def test_seed_summary_reports_every_seed_mean_and_outcome_counts():
    config = {"seeds": [42, 43], "comparators": ["logreg"]}
    models, primary, comparisons = {}, {}, {}
    for seed, (ap, rate, result) in {42: (0.2, 0.5, "tie"), 43: (0.4, None, "success")}.items():
        name = f"mlp_s{seed}"
        timing = dict.fromkeys(("detected", "timely", "late", "early", "missed", "false_alarms"), 1)
        models[name] = {"groups": {"overall": {"average_precision": ap, "f1": 0.1}}}
        models[name]["alert_timing"] = timing
        primary[name] = {"timely_rate": rate, "false_alarms_per_race": 0.25}
        comparisons[f"{name} minus logreg"] = {"outcome": result}
    summary = n1.seed_summary(config, models, primary, comparisons)
    assert list(summary) == ["mlp"]
    assert summary["mlp"]["mean"]["average_precision"] == pytest.approx(0.3)
    assert summary["mlp"]["mean"]["timely_rate"] is None  # undefined for one seed
    assert summary["mlp"]["outcomes"]["logreg"] == {
        "per_seed": {"mlp_s42": "tie", "mlp_s43": "success"},
        "success": 1,
        "tie": 1,
    }


# Test gate ----------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    config = n1.load_config()
    for module in (n1, u3):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    write_json(tmp_path / "freeze.json", {"task": "N1"})
    config["freeze"] = "freeze.json"
    config["paths"] = config["paths"] | {
        "runs": "runs/n1",
        "test_marker": "runs/n1/test.started.json",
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
    record = {"block": "test", "reference": "Approval in chat", "freeze_sha256": None}
    record["freeze_sha256"] = digest(root / "freeze.json")
    write_json(root / "approval.json", record | changes)
    return "approval.json"


def test_test_needs_a_tracked_approval_bound_to_the_n1_freeze(repo, monkeypatch):
    root, config = repo
    _git_state(monkeypatch)
    with pytest.raises(ValueError, match="requires --approval"):
        n1.test_preconditions(config, None)
    assert n1.test_preconditions(config, _approval(root))["reference"] == "Approval in chat"
    with pytest.raises(ValueError, match="bound to a different"):
        n1.test_preconditions(config, _approval(root, freeze_sha256="0" * 64))
    _git_state(monkeypatch, tracked=False)
    with pytest.raises(ValueError, match="not tracked"):
        n1.test_preconditions(config, _approval(root))


def test_test_run_marker_is_single_use(repo, monkeypatch):
    root, config = repo
    _git_state(monkeypatch)
    marker = n1.claim_test_run(config, {"reference": "x"})
    assert json.loads(marker.read_text())["approval"] == {"reference": "x"}
    with pytest.raises(FileExistsError, match="runs only once"):
        n1.claim_test_run(config, {"reference": "x"})
    with pytest.raises(FileExistsError, match="runs only once"):
        n1.test_preconditions(config, _approval(root))


def test_test_without_approval_reads_no_data_and_loads_no_model(repo, monkeypatch):
    _, config = repo
    calls = []
    for module, name in (
        (n1, "freeze_check"),
        (n1, "score_model"),
        (u3, "freeze_check"),
        (u3, "build_block"),
        (u3, "test_races"),
    ):

        def fake(*args, _name=name, **kwargs):
            calls.append(_name)
            raise AssertionError(f"{_name} must not run")

        monkeypatch.setattr(module, name, fake)
    with pytest.raises(ValueError, match="requires --approval"):
        n1.test(config, None)
    assert calls == []
