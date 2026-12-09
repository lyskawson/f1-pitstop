import ast
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"
RUNS = ["20260101T000000Z_gru_s42_abcd1234", "20260101T000000Z_mlp_s42_abcd1234"]


def make_pack(path):
    rows = [
        (race, drv, lap)
        for race in ["2023_01_Race", "2023_02_Race"]
        for drv in ["1", "44"]
        for lap in range(1, 21)
    ]
    samples = pd.DataFrame(rows, columns=["race_id", "driver_number", "lap_number"])
    samples["row_id"] = range(len(samples))
    samples["y"] = (samples.lap_number % 9 == 0).astype("int8")
    samples["split"] = samples.race_id.map({"2023_01_Race": "val", "2023_02_Race": "test"})
    samples["sc"] = samples.lap_number.between(5, 6)
    samples["vsc"] = samples.lap_number == 12
    samples["special_tyre_rule"] = False
    samples.to_parquet(path / "samples.parquet")
    preds = pd.concat([samples.assign(run_id=r) for r in RUNS], ignore_index=True)
    preds["score"] = (preds.lap_number % 10) / 10
    preds["target_lap"] = preds.lap_number + 1
    preds[
        ["race_id", "driver_number", "lap_number", "run_id", "split", "y", "score", "target_lap"]
    ].to_parquet(path / "predictions.parquet")
    (path / "thresholds.json").write_text(
        json.dumps({r: {"run_id": r, "threshold": 0.5, "chosen_on_split": "val"} for r in RUNS})
    )
    (path / "metadata.json").write_text(json.dumps({"event_names": {"2023_01_Race": "Test GP"}}))
    (path / "metrics.json").write_text(
        json.dumps({r: metrics_record(r, i) for i, r in enumerate(RUNS)})
    )


def metrics_record(run_id, i):
    group = {
        "average_precision": [0.111, 0.211][i],
        "prevalence": 0.05,
        "precision": 0.2,
        "recall": 0.3,
        "f1": 0.24,
        "events": {"1": {"f1": 0.25, "false_alarms_per_race": 7.5}},
        "confidence_intervals": {"average_precision": {"lower": 0.1, "upper": 0.2}},
    }
    return {"run_id": run_id, "splits": {"test": {"overall": group}}}


def run_app(monkeypatch, pack):
    monkeypatch.setenv("PITSTOP_DEMO_DIR", str(pack))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_default_run(tmp_path, monkeypatch):
    make_pack(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Race view",
        "Field heatmap",
        "Model comparison",
        "Verstappen (exp. 2)",
    ]
    assert len(at.selectbox) == 3
    assert len(at.get("vega_lite_chart")) == 3
    assert len(at.tabs[3].info) == 2  # no demo/n1 and no demo/v2 in this pack
    assert len(at.dataframe) == 1


def test_switch_race_model_driver(tmp_path, monkeypatch):
    make_pack(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    for box, value in [(0, "2023_02_Race"), (1, RUNS[1]), (2, "44")]:
        at.selectbox[box].select(value).run()
        assert not at.exception
        assert at.selectbox[box].value == value
        assert len(at.get("vega_lite_chart")) == 3


def test_heatmap_follows_race_and_model(tmp_path, monkeypatch):
    make_pack(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    before = at.tabs[1].get("vega_lite_chart")[0].proto.spec
    at.selectbox[0].select("2023_02_Race").run()
    at.selectbox[1].select(RUNS[1]).run()
    assert not at.exception
    assert len(at.tabs[1].get("vega_lite_chart")) == 1
    assert at.tabs[1].get("vega_lite_chart")[0].proto.spec != before


def test_comparison_shows_metrics_unchanged(tmp_path, monkeypatch):
    make_pack(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    table = at.dataframe[0].value
    assert list(table.ap) == [0.111, 0.211]
    assert list(table.model) == ["gru", "mlp"]
    assert list(table.seed) == ["s42", "s42"]


def test_missing_metrics_only_affects_comparison(tmp_path, monkeypatch):
    make_pack(tmp_path)
    (tmp_path / "metrics.json").unlink()
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[2].info) == 1
    assert len(at.tabs[0].get("vega_lite_chart")) == 1
    assert len(at.tabs[1].get("vega_lite_chart")) == 1


def test_inconsistent_metrics_shows_error(tmp_path, monkeypatch):
    make_pack(tmp_path)
    (tmp_path / "metrics.json").write_text(json.dumps({RUNS[0]: {"splits": {}}}))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[2].error) == 1
    assert len(at.tabs[1].get("vega_lite_chart")) == 1


def test_missing_threshold_shows_error(tmp_path, monkeypatch):
    make_pack(tmp_path)
    (tmp_path / "thresholds.json").write_text(json.dumps({RUNS[0]: {"threshold": 0.5}}))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.error) == 0
    at.selectbox[1].select(RUNS[1]).run()
    assert not at.exception
    assert len(at.tabs[0].error) == 1
    assert len(at.tabs[2].get("vega_lite_chart")) == 1


def test_missing_pack_shows_info(tmp_path, monkeypatch):
    at = run_app(monkeypatch, tmp_path / "nope")
    assert not at.exception
    assert len(at.info) == 1


def test_app_has_no_heavy_imports():
    banned = {"torch", "lightgbm", "fastf1", "pitstop", "sklearn"}
    imported = set()
    for node in ast.walk(ast.parse(APP.read_text())):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert not imported & banned


V2_MODELS = ["traffic_logreg", "focal_logreg", "all_driver_logreg", "constant"]
V2_RACES = ["2025_14_R", "2025_23_R"]


def make_v2_pack(path, models=V2_MODELS):
    """Synthetic demo/v2 or demo/n1 pack: one stop per race on target lap 6."""
    path.mkdir()
    laps = pd.DataFrame([(r, "1", lap) for r in V2_RACES for lap in range(1, 11)])
    laps.columns = ["race_id", "driver_number", "lap_number"]
    laps["target_lap"] = laps.lap_number + 1
    laps["y"] = (laps.target_lap == 6).astype("int8")
    laps["sc"] = laps.lap_number == 3
    laps["vsc"] = False
    laps["special_tyre_rule"] = laps.race_id == "2025_23_R"
    laps["score"] = laps.lap_number / 10
    preds = pd.concat([laps.assign(model=m) for m in models], ignore_index=True)
    preds.to_parquet(path / "predictions.parquet")
    episodes = pd.DataFrame(
        [
            (models[0], "2025_14_R", 4, 5, 6, -1, "timely", 0.5),
            (models[0], "2025_14_R", 7, 8, None, None, "false_alarm", 0.8),
            (models[1], "2025_14_R", None, None, 6, None, "missed", None),
        ],
        columns=[
            "model",
            "race_id",
            "alert_lap",
            "forecast_lap",
            "stop_lap",
            "offset",
            "class",
            "alert_score",
        ],
    )
    for column in ("alert_lap", "forecast_lap", "stop_lap", "offset"):
        episodes[column] = episodes[column].astype("Int64")
    episodes.to_parquet(path / "episodes.parquet")
    (path / "thresholds.json").write_text(json.dumps({m: 0.4 for m in models}))
    timing = {"stops": 1, "detected": 1, "timely": 1, "late": 0, "false_alarms": 1}
    timing |= {"early": 1, "missed": 0}
    record = {
        "threshold": 0.4,
        "timely_rate": 0.5,
        "false_alarms_per_race": 0.5,
        "alert_timing": timing,
        "average_precision": 0.25,
        "average_precision_ci95": {"lower": 0.1, "upper": 0.4},
        "races": {r: timing for r in V2_RACES},
    }
    comparison = {
        "outcome": "tie",
        "difference": 0.0,
        "interval": {"lower": -0.3, "upper": 0.3},
        "level": 0.975,
    }
    metrics = {
        "eligibility": {"eligible_races": V2_RACES, "scored_laps": 20, "labelled_changes": 2},
        "models": {m: record for m in models},
        "comparisons": {
            "traffic_logreg minus focal_logreg": comparison,
            "traffic_logreg minus all_driver_logreg": comparison,
        },
    }
    (path / "metrics.json").write_text(json.dumps(metrics))
    names = {"2025_14_R": "Hungarian Grand Prix", "2025_23_R": "Qatar Grand Prix"}
    (path / "metadata.json").write_text(json.dumps({"event_names": names}))


def run_v2(tmp_path, monkeypatch):
    make_pack(tmp_path)
    make_v2_pack(tmp_path / "v2")
    return run_app(monkeypatch, tmp_path)


def test_v2_tab_renders(tmp_path, monkeypatch):
    at = run_v2(tmp_path, monkeypatch)
    tab = at.expander[0]
    assert not at.exception
    assert len(tab.get("vega_lite_chart")) == 1
    assert at.multiselect(key="v2_models").value == ["traffic_logreg", "focal_logreg"]
    assert len(tab.dataframe) == 2
    assert list(tab.dataframe[1].value["timely"]) == ["1 / 2"] * 4
    assert sum("**tie**" in m.value for m in tab.markdown) == 1
    assert len(tab.warning) == 0


def test_v2_switch_race_and_models(tmp_path, monkeypatch):
    at = run_v2(tmp_path, monkeypatch)
    before = at.expander[0].get("vega_lite_chart")[0].proto.spec
    at.selectbox(key="v2_race").select("2025_23_R").run()
    assert not at.exception
    assert len(at.expander[0].warning) == 1  # Qatar: special tyre rule race
    at.multiselect(key="v2_models").select("constant").run()
    assert not at.exception
    assert len(at.expander[0].dataframe[0].value) == 3
    assert at.expander[0].get("vega_lite_chart")[0].proto.spec != before
    at.multiselect(key="v2_models").set_value([]).run()
    assert not at.exception
    assert len(at.expander[0].info) == 1
    assert len(at.expander[0].warning) == 1  # the race flag does not depend on the models
    assert len(at.expander[0].get("vega_lite_chart")) == 0


def test_v2_inconsistent_pack_only_affects_its_tab(tmp_path, monkeypatch):
    make_pack(tmp_path)
    make_v2_pack(tmp_path / "v2")
    (tmp_path / "v2" / "thresholds.json").write_text(json.dumps({"constant": 0.1}))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.expander[0].error) == 1
    assert len(at.tabs[0].get("vega_lite_chart")) == 1
    assert len(at.tabs[2].dataframe) == 1


def test_v2_missing_file_shows_info(tmp_path, monkeypatch):
    make_pack(tmp_path)
    make_v2_pack(tmp_path / "v2")
    (tmp_path / "v2" / "episodes.parquet").unlink()
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.expander[0].info) == 1
    assert len(at.tabs[1].get("vega_lite_chart")) == 1


N1_MODELS = [f"{n}_s{s}" for n in ("mlp", "gru", "tcn") for s in (42, 43, 44)]


def run_n1(tmp_path, monkeypatch):
    make_pack(tmp_path)
    make_v2_pack(tmp_path / "n1", N1_MODELS)
    return run_app(monkeypatch, tmp_path)


def test_n1_view_renders_one_network(tmp_path, monkeypatch):
    at = run_n1(tmp_path, monkeypatch)
    assert not at.exception
    assert at.radio(key="n1_network").value == "mlp"
    assert at.radio(key="n1_seed").value == 42
    summary = at.tabs[3].dataframe[1].value
    assert len(summary) == 9
    assert list(summary.network.unique()) == ["MLP", "GRU", "TCN"]
    assert len(at.expander[0].info) == 1  # no demo/v2: only the old section says so


def test_n1_switch_race_network_and_seed(tmp_path, monkeypatch):
    at = run_n1(tmp_path, monkeypatch)
    before = at.tabs[3].get("vega_lite_chart")[0].proto.spec
    at.radio(key="n1_network").set_value("tcn").run()
    at.radio(key="n1_seed").set_value(44).run()
    assert not at.exception
    assert at.tabs[3].get("vega_lite_chart")[0].proto.spec != before
    at.selectbox(key="n1_race").select("2025_23_R").run()
    assert not at.exception
    assert len(at.tabs[3].warning) == 1  # special tyre rule race
