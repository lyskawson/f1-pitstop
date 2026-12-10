import ast
import hashlib
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"
RACES = ["2025_14_R", "2025_15_R"]
SEEDS = (42, 43, 44)
EXP1 = [f"{m}_s{s}" for m in ("constant", "logreg", "lightgbm", "mlp", "gru", "tcn") for s in SEEDS]
EXP2 = [f"{st}_{n}_s{s}" for st in "AB" for n in ("mlp", "gru", "tcn") for s in SEEDS]
TIMING = {
    "stops": 2,
    "alerts": 3,
    "detected": 2,
    "timely": 1,
    "early": 0,
    "late": 1,
    "missed": 0,
    "false_alarms": 1,
    "false_alarms_per_race": 0.5,
}


def make_rows(models, drivers):
    rows = pd.DataFrame(
        [(r, d, lap) for r in RACES for d in drivers for lap in range(1, 21)],
        columns=["race_id", "driver_number", "lap_number"],
    )
    rows["target_lap"] = rows.lap_number + 1
    rows["y"] = (rows.lap_number == 9).astype("int8")
    rows["sc"] = rows.lap_number.between(5, 6)
    rows["vsc"] = False
    rows["special_tyre_rule"] = rows.race_id == RACES[1]
    rows["tyre_age"] = rows.lap_number
    rows["stint_deg"] = rows.lap_number * 0.05
    for i, model in enumerate(models):
        # Every model and every seed gets different scores, so a control must change the chart.
        rows[model] = ((rows.lap_number + i) % 10) / 10
    return rows


def make_episodes(models, drivers):
    rows = []
    for model in models:
        for race in RACES:
            for driver in drivers:
                rows += [
                    (model, race, driver, 9, 10, 10, 0, "timely", 0.9),
                    (model, race, driver, 14, 15, None, None, "false_alarm", 0.5),
                ]
    columns = [
        "model",
        "race_id",
        "driver_number",
        "alert_lap",
        "forecast_lap",
        "stop_lap",
        "offset",
        "class",
        "alert_score",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    for column in ("alert_lap", "forecast_lap", "stop_lap", "offset"):
        frame[column] = frame[column].astype("Int16")
    return frame


def write_pack(path, rows, episodes, metrics, models):
    path.mkdir(parents=True)
    rows.to_parquet(path / "rows.parquet", index=False)
    episodes.to_parquet(path / "episodes.parquet", index=False)
    (path / "metrics.json").write_text(json.dumps(metrics))
    payload = ("rows.parquet", "episodes.parquet", "metrics.json")
    meta = {
        "models": models,
        "event_names": {RACES[0]: "Hungarian Grand Prix"},
        "payload_sha256": {n: hashlib.sha256((path / n).read_bytes()).hexdigest() for n in payload},
    }
    (path / "metadata.json").write_text(json.dumps(meta))


def make_exp1(path):
    drivers = ["1", "4", "44"]
    runs = {}
    for i, name in enumerate(EXP1):
        model, seed = name.split("_s")
        runs[name] = {
            "model": model,
            "seed": int(seed),
            "threshold": 0.5,
            "average_precision": 0.1 + i / 1000,
            "average_precision_95": [0.05, 0.15],
            "f1": 0.2,
            "precision": 0.15,
            "recall": 0.3,
            "timing": TIMING,
        }
    metrics = {
        "test": {"races": RACES, "rows": 120, "changes": 6, "drivers": 3},
        "runs": runs,
    }
    write_pack(path, make_rows(EXP1, drivers), make_episodes(EXP1, drivers), metrics, EXP1)


def make_exp2(path):
    models = {}
    for i, name in enumerate(EXP2):
        stage, network, seed = name.split("_")
        models[name] = {
            "stage": stage,
            "network": network,
            "seed": int(seed[1:]),
            "threshold": 0.4 + i / 100,
            "average_precision": 0.2,
            "f1": 0.2,
            "timing": TIMING,
            "races": {race: TIMING for race in RACES},
        }
    sides = ("v1", "stage_a", "stage_b")
    start = [
        {
            "network": n,
            "side": s,
            "average_precision": 0.175,
            "f1": 0.172,
            "timely_rate": 0.0,
            "false_alarms_per_race": 0.909,
        }
        for n in ("mlp", "gru", "tcn")
        for s in sides
    ]
    comparisons = {f"c{i}": {"outcome": "failure"} for i in range(27)}
    metrics = {
        "test": {"races": RACES, "rows": 40, "changes": 2},
        "models": models,
        "comparisons": comparisons,
        "start_table": start,
    }
    write_pack(path, make_rows(EXP2, ["1"]), make_episodes(EXP2, ["1"]), metrics, EXP2)


R1_ARMS = ("R0", "R1", "R1L", "R2", "R3", "R3L")
R1_MODELS = [f"{a}_s{s}" for a in R1_ARMS for s in SEEDS]


def make_r1(path):
    rows = make_rows(R1_MODELS, ["1", "44"]).drop(columns=["target_lap", "y", "tyre_age"])
    rows["y_next"] = (rows.lap_number == 9).astype("int8")
    rows["y_paper"] = pd.array((rows.lap_number == 10).astype("int8"), dtype="Int8")
    rows.loc[rows.lap_number == 1, "y_paper"] = pd.NA
    rows["position"] = (rows.lap_number % 5 + 1).astype("int16")
    rows["lap_time_s"] = 80.0 + rows.lap_number
    means = {"precision": 0.5, "recall": 0.5, "f1": 0.5, "auc_pr": 0.6}
    arms = {
        arm: {"rows": 40, "positives": 2, "races": 2, "seed_means": means}
        for arm in (*R1_ARMS, "R4")
    }
    arms["R4"]["races"] = 74
    steps = [
        {"from": a, "to": b, "f1_change": 0.1, "auc_pr_change": -0.1}
        for a, b in [
            ("R0", "R1"),
            ("R1", "R1L"),
            ("R1", "R2"),
            ("R2", "R3"),
            ("R3", "R3L"),
            ("R3L", "R4"),
        ]
    ]
    metrics = {
        "test": {"races": RACES, "rows": 80, "in_laps": 4, "drivers": 2},
        "thresholds": {m: 0.5 for m in R1_MODELS},
        "arms": arms,
        "steps": steps,
    }
    path.mkdir(parents=True)
    rows.to_parquet(path / "rows.parquet", index=False)
    (path / "metrics.json").write_text(json.dumps(metrics))
    meta = {
        "arms": list(R1_ARMS),
        "models": R1_MODELS,
        "event_names": {RACES[0]: "Hungarian Grand Prix"},
        "payload_sha256": {
            n: hashlib.sha256((path / n).read_bytes()).hexdigest()
            for n in ("rows.parquet", "metrics.json")
        },
    }
    (path / "metadata.json").write_text(json.dumps(meta))


def make_replay(path):
    """Two drivers, 21 laps each; driver 1 (Verstappen) pits on lap 10; SC on laps 5-6."""
    rows = []
    for pace, race in zip((90, 92), RACES, strict=True):
        for driver, driver_id, team in [("1", "max-verstappen", "red-bull"), ("44", "x-ham", "")]:
            for lap in range(1, 22 - (driver == "44")):  # 44 finishes one lap down
                end = 100.0 + pace * lap + (driver == "44") * (1 + lap * 5)
                rows.append(
                    {
                        "race_id": race,
                        "driver_number": driver,
                        "driver_id": driver_id,
                        "team_id": team,
                        "label": driver_id.split("-")[-1][:3].upper(),
                        "lap_number": lap,
                        "time_s": end,
                        "lap_time_s": float(pace),
                        "lap_start_s": end - pace,
                        "position": 1 if driver == "1" else 2,
                        "pit_in_s": end - 5 if driver == "1" and lap == 10 else None,
                        "pit_out_s": end - 70 if driver == "1" and lap == 11 else None,
                        "pit_lane_from_s": end - 5 if driver == "1" and lap == 10 else None,
                        "pit_lane_to_s": end + 20 if driver == "1" and lap == 10 else None,
                        "compound": "SOFT",
                        "track_status": "4" if lap in (5, 6) else "1",
                    }
                )
    path.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(path / "laps.parquet", index=False)
    pit = [[90, 90], [200, 90]]
    square = [[100 + 6 * i, 100] for i in range(100)] + [[700, 100 + 3 * i] for i in range(100)]
    circuits = {
        race: {"circuit": f"c{i}", "name": f"Ring {i}", "points": square, "pit": pit}
        for i, race in enumerate(RACES)
    }
    (path / "circuits.json").write_text(json.dumps(circuits))
    meta = {
        "races": RACES,
        "event_names": {RACES[0]: "Hungarian Grand Prix"},
        "race_start_s": {race: 100.0 for race in RACES},
        "payload_sha256": {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in ("laps.parquet", "circuits.json")
        },
    }
    (path / "metadata.json").write_text(json.dumps(meta))


def make_packs(root):
    make_exp1(root / "exp1")
    make_exp2(root / "exp2")
    make_r1(root / "r1")
    make_replay(root / "replay")


def run_app(monkeypatch, root):
    monkeypatch.setenv("PITSTOP_DEMO_DIR", str(root))
    return AppTest.from_file(str(APP), default_timeout=60).run()


def charts(tab):
    return tab.get("vega_lite_chart")


def spec(tab, index=0):
    return charts(tab)[index].proto.spec


def player(at):
    frames = at.tabs[4].get("iframe")
    return frames[0].proto.srcdoc if frames else None


def player_data(at):
    page = player(at)
    return json.loads(page.split("const DATA = ", 1)[1].split(";\nconst SPEEDS", 1)[0])


def test_five_tabs_render(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Start",
        "Eksperyment 1 — cała stawka (baseline)",
        "Eksperyment 2 — Verstappen",
        "Porównanie z artykułem",
        "Odtworzenie wyścigu",
    ]
    start, exp1, exp2, paper, replay = at.tabs
    assert player(at) and not replay.error and not replay.info
    assert len(charts(paper)) == 2 and len(paper.dataframe) == 2
    assert len(start.dataframe) == 1 and not charts(start)
    assert len(charts(exp1)) == 2 and len(exp1.dataframe) == 1
    assert len(charts(exp2)) == 1 and len(exp2.dataframe) == 2
    assert not at.error and not at.info


def test_start_table_copies_the_pack(tmp_path, monkeypatch):
    make_packs(tmp_path)
    table = run_app(monkeypatch, tmp_path).tabs[0].dataframe[0].value
    assert len(table) == 9
    assert list(table.iloc[0]) == ["MLP", "Eksp. 1 (v1)", "0.175", "0.172", "0.000", "0.91"]


def test_exp1_controls_change_the_chart(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    before = spec(at.tabs[1])
    for key, value in [
        ("exp1_race", RACES[1]),
        ("exp1_driver", "44"),
        ("exp1_model", "tcn"),
    ]:
        at.selectbox(key=key).select(value).run()
        assert not at.exception
        after = spec(at.tabs[1])
        assert after != before
        before = after
    assert len(at.tabs[1].warning) == 1  # the second race has a special tyre rule


def test_exp1_seed_control(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert at.radio(key="exp1_seed").value == 42
    chart, heatmap = spec(at.tabs[1]), spec(at.tabs[1], 1)
    at.radio(key="exp1_seed").set_value(44).run()
    assert not at.exception
    assert spec(at.tabs[1]) != chart and spec(at.tabs[1], 1) != heatmap


def test_exp1_results_table_lists_all_runs(tmp_path, monkeypatch):
    make_packs(tmp_path)
    table = run_app(monkeypatch, tmp_path).tabs[1].dataframe[0].value
    assert len(table) == 18
    assert list(table.model[:4]) == ["Stała", "Stała", "Stała", "Regresja logistyczna"]
    assert list(table.ziarno[:3]) == [42, 43, 44]


def test_exp2_controls_and_seed_change_the_chart(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert at.radio(key="exp2_seed").value == 42
    before = spec(at.tabs[2])
    for key, value in [("exp2_stage", "B"), ("exp2_network", "tcn"), ("exp2_seed", 43)]:
        at.radio(key=key).set_value(value).run()
        assert not at.exception
        after = spec(at.tabs[2])
        assert after != before
        before = after
    at.selectbox(key="exp2_race").select(RACES[1]).run()
    assert spec(at.tabs[2]) != before
    table = at.tabs[2].dataframe[1].value
    assert len(table) == 9 and "B: na czas" in table.columns


def test_missing_exp1_pack_only_affects_its_tab(tmp_path, monkeypatch):
    make_exp2(tmp_path / "exp2")
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[1].info) == 1 and not charts(at.tabs[1])
    assert len(charts(at.tabs[2])) == 1 and len(at.tabs[0].dataframe) == 1
    assert not at.tabs[0].info and not at.tabs[2].info


def test_missing_exp2_pack_only_affects_start_table_and_its_tab(tmp_path, monkeypatch):
    make_exp1(tmp_path / "exp1")
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[2].info) == 1 and len(at.tabs[0].info) == 1
    assert len(charts(at.tabs[1])) == 2 and not at.tabs[1].info


def test_tampered_pack_shows_an_error_in_its_tab(tmp_path, monkeypatch):
    make_packs(tmp_path)
    metrics = tmp_path / "exp1" / "metrics.json"
    metrics.write_text(metrics.read_text().replace("0.15", "0.16"))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[1].error) == 1 and "metrics.json" in at.tabs[1].error[0].value
    assert not at.tabs[2].error and len(charts(at.tabs[2])) == 1


def test_pack_without_a_model_shows_an_error(tmp_path, monkeypatch):
    make_packs(tmp_path)
    meta_path = tmp_path / "exp2" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["models"].append("B_lstm_s42")
    meta_path.write_text(json.dumps(meta))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[2].error) == 1 and len(at.tabs[0].error) == 1
    assert not at.tabs[1].error


def test_no_packs_shows_info_in_each_tab(tmp_path, monkeypatch):
    at = run_app(monkeypatch, tmp_path / "nope")
    assert not at.exception
    assert [len(t.info) for t in at.tabs] == [1, 1, 1, 1, 1]


def test_paper_tables_copy_the_pack(tmp_path, monkeypatch):
    make_packs(tmp_path)
    results, steps = run_app(monkeypatch, tmp_path).tabs[3].dataframe
    assert list(results.value["ramię"]) == [*R1_ARMS, "R4"]
    assert list(results.value.iloc[0][["wiersze testowe", "F1", "AUC-PR"]]) == [
        40,
        "0.500",
        "0.600",
    ]
    assert list(steps.value["krok"])[-1] == "R3L → R4"
    assert list(steps.value["zmiana AUC-PR"])[0] == "-0.100"


def test_paper_controls_change_the_chart(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert at.selectbox(key="r1_arm").value == "R1" and at.radio(key="r1_seed").value == 42
    assert not any(o.startswith("R4") for o in at.selectbox(key="r1_arm").options)
    before = spec(at.tabs[3], 1)
    for key, value in [("r1_race", RACES[1]), ("r1_driver", "44"), ("r1_arm", "R0")]:
        at.selectbox(key=key).select(value).run()
        assert not at.exception
        after = spec(at.tabs[3], 1)
        assert after != before
        before = after
    assert at.tabs[3].caption[-1].value.startswith("R0:")
    at.radio(key="r1_seed").set_value(44).run()
    assert spec(at.tabs[3], 1) != before


def test_missing_r1_pack_only_affects_its_tab(tmp_path, monkeypatch):
    make_exp1(tmp_path / "exp1")
    make_exp2(tmp_path / "exp2")
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[3].info) == 1 and not charts(at.tabs[3])
    assert not any(t.info or t.error for t in at.tabs[:3])


def test_tampered_r1_pack_shows_an_error_in_its_tab(tmp_path, monkeypatch):
    make_packs(tmp_path)
    metrics = tmp_path / "r1" / "metrics.json"
    metrics.write_text(metrics.read_text().replace("0.6", "0.7"))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[3].error) == 1 and "metrics.json" in at.tabs[3].error[0].value
    assert not any(t.error for t in at.tabs[:3]) and len(charts(at.tabs[2])) == 1


def test_app_has_no_heavy_imports():
    banned = {"torch", "lightgbm", "fastf1", "pitstop", "sklearn"}
    imported = set()
    for node in ast.walk(ast.parse(APP.read_text())):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert not imported & banned


def test_replay_controls_change_the_player(tmp_path, monkeypatch):
    make_packs(tmp_path)
    at = run_app(monkeypatch, tmp_path)
    assert at.radio(key="replay_seed").value == 42
    before = player(at)
    for key, value in [("replay_stage", "B"), ("replay_network", "tcn"), ("replay_seed", 44)]:
        at.radio(key=key).set_value(value).run()
        assert not at.exception
        after = player(at)
        assert after != before
        before = after
    at.selectbox(key="replay_race").select(RACES[1]).run()
    assert player(at) != before
    assert player_data(at)["focus"]["title"] == "Verstappen — TCN, etap B, ziarno 44"


def test_replay_shows_predictions_only_when_known(tmp_path, monkeypatch):
    make_packs(tmp_path)
    data = player_data(run_app(monkeypatch, tmp_path))
    assert data["laps"] == 21 and data["end"] == 1901.0  # the lapped car ends last
    ver = next(car for car in data["cars"] if car["focus"])
    assert ver["label"] == "VER" and ver["ends"][:2] == [90.0, 180.0]
    assert ver["pits"] == [[895.0, 920.0]] and not ver["retired"]
    lapped = next(car for car in data["cars"] if not car["focus"])
    assert len(lapped["ends"]) == 20 and lapped["ends"][-1] > ver["ends"][-1]
    assert not lapped["retired"]  # one lap down but finished after the winner
    focus = data["focus"]
    assert focus["threshold"] == 0.4  # A_mlp_s42 in the synthetic exp2 pack
    # The score for lap t+1 appears when Verstappen's lap t ends.
    assert [(p["lap"], p["t"]) for p in focus["scores"][:2]] == [(2, 90.0), (3, 180.0)]
    assert focus["changes"] == [{"t": 895.0, "lap": 10}]  # his pit entry on lap 10
    timely, false_alarm = focus["alarms"]
    assert (timely["t"], timely["label"], timely["reveal"]) == (810.0, "na czas", 895.0)
    assert (false_alarm["t"], false_alarm["reveal"]) == (1260.0, data["end"])
    assert data["neutral"][0] == {"lap": 5, "kind": "SC", "from": 360.0, "to": 450.0}
    assert data["track"]["name"] == "Ring 0" and data["track"]["points"][0] == [100, 100]


def test_player_makes_no_network_request(tmp_path, monkeypatch):
    make_packs(tmp_path)
    page = player(run_app(monkeypatch, tmp_path))
    assert "<script src" not in page and "<link" not in page
    assert page.count("http") == page.count("http://www.w3.org/2000/svg")


def test_missing_replay_pack_only_affects_its_tab(tmp_path, monkeypatch):
    make_exp1(tmp_path / "exp1")
    make_exp2(tmp_path / "exp2")
    make_r1(tmp_path / "r1")
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[4].info) == 1 and player(at) is None
    assert not any(t.info or t.error for t in at.tabs[:4])
    assert len(charts(at.tabs[1])) == 2 and len(charts(at.tabs[3])) == 2


def test_tampered_replay_pack_shows_an_error_in_its_tab(tmp_path, monkeypatch):
    make_packs(tmp_path)
    laps = tmp_path / "replay" / "laps.parquet"
    pd.read_parquet(laps).iloc[:-1].to_parquet(laps, index=False)
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[4].error) == 1 and "laps.parquet" in at.tabs[4].error[0].value
    assert player(at) is None
    assert not any(t.error for t in at.tabs[:4]) and len(charts(at.tabs[2])) == 1


def test_tampered_circuit_outline_shows_an_error_in_its_tab(tmp_path, monkeypatch):
    make_packs(tmp_path)
    circuits = tmp_path / "replay" / "circuits.json"
    circuits.write_text(circuits.read_text().replace("Ring 1", "Ring 2"))
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert len(at.tabs[4].error) == 1 and "circuits.json" in at.tabs[4].error[0].value
    assert player(at) is None and not any(t.error for t in at.tabs[:4])
