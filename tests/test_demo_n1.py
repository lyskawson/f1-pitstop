import json

import pandas as pd
import pytest
from test_demo_v2 import RACES, THRESHOLDS, make_inputs, write_result

from pitstop import demo_n1

# The synthetic U4 run doubles as an N1 run: its three frozen models stand in for networks.
NAMES = tuple(THRESHOLDS)


def run_export(path, monkeypatch):
    monkeypatch.setattr(demo_n1, "NETWORKS", NAMES)
    return demo_n1.export(
        run_dir=path / "run",
        result_path=path / "result.json",
        freeze_path=path / "freeze.json",
        events=path / "events.json",
        output_dir=path / "pack",
        code_commit="abc123",
    )


def test_export_copies_only_the_networks(tmp_path, monkeypatch):
    make_inputs(tmp_path)
    meta = run_export(tmp_path, monkeypatch)
    pack = tmp_path / "pack"
    assert sorted(pd.read_parquet(pack / "predictions.parquet").model.unique()) == sorted(NAMES)
    assert json.loads((pack / "thresholds.json").read_text()) == THRESHOLDS
    metrics = json.loads((pack / "metrics.json").read_text())
    assert metrics["comparisons"] == {}
    assert sorted(metrics["models"]) == sorted(NAMES)
    assert meta["event_names"] == {r: f"GP {r}" for r in RACES}


def test_totals_mismatch_fails(tmp_path, monkeypatch):
    result = make_inputs(tmp_path)
    result["secondary"]["models"]["focal_logreg"]["alert_timing"]["timely"] += 1
    write_result(tmp_path, result)
    with pytest.raises(ValueError, match="Episode totals"):
        run_export(tmp_path, monkeypatch)


def test_other_run_is_refused(tmp_path, monkeypatch):
    make_inputs(tmp_path)
    (tmp_path / "run" / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="not the N1 test run"):
        run_export(tmp_path, monkeypatch)
