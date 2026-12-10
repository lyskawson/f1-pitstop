import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pitstop.dashboard_replay import (
    circuit_outlines,
    export_replay,
    fit,
    label,
    labels,
    orient,
    point_at,
    project,
    resample,
)

RACES = ["2025_14_R", "2025_15_R"]
DRIVERS = {"1": "max-verstappen", "44": "lewis-hamilton", "55": "carlos-sainz-jr"}
TEAMS = {"1": "red-bull", "44": "ferrari", "55": "williams"}


def lap(race, driver, number, time, lap_time, **extra):
    row = {
        "race_id": race,
        "DriverNumber": driver,
        "LapNumber": number,
        "Time": time,
        "LapTime": lap_time,
        "PitInTime": np.nan,
        "PitOutTime": np.nan,
        "Stint": 1.0,
        "Compound": "MEDIUM",
        "TyreLife": float(number),
        "Position": 1.0,
        "TrackStatus": "1",
        "IsAccurate": True,
        "FastF1Generated": False,
    }
    return row | extra


def make_laps():
    rows = []
    for race in [*RACES, "2025_12_R"]:  # the third race is outside the test block
        # Driver 1: lap 1 starts at 100 s; pit stop: in on lap 2, out on lap 3.
        rows += [
            lap(race, "1", 1, 190.0, 90.0),
            lap(race, "1", 2, 280.0, 90.0, PitInTime=275.0, TrackStatus="14"),
            lap(race, "1", 3, 375.0, 95.0, PitOutTime=295.0, Stint=2.0),
            lap(race, "1", 4, 465.0, 90.0, Stint=2.0),
        ]
        # Driver 44: later lap-1 start, a missing lap time on lap 3, retires after lap 3.
        rows += [
            lap(race, "44", 1, 192.0, 91.0),
            lap(race, "44", 2, 283.0, 91.0),
            lap(race, "44", 3, 376.5, np.nan),
            lap(race, "44", 4, 470.0, np.nan, FastF1Generated=True),
        ]
        # Driver 55: pit-lane start (PitOutTime on lap 1, no PitInTime before it).
        rows += [
            lap(race, "55", 1, 200.0, 95.0, PitOutTime=112.0),
            lap(race, "55", 2, 291.0, 91.0),
        ]
    return pd.DataFrame(rows)


# A square of side 0.01 degrees at the equator: points 0-3 counter-clockwise, closed.
SQUARE = [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0]]


def make_circuits(folder):
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for race in RACES:
        feature = {"properties": {"Name": f"Ring {race}"}, "geometry": {"coordinates": SQUARE}}
        path = folder / f"c-{race}.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"races": {race: f"c-{race}" for race in RACES}, "sha256": hashes}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    entries = {f"c-{race}": {"start_index": 1, "direction": "as_listed"} for race in RACES}
    (folder / "start_finish.json").write_text(json.dumps({"circuits": entries}))
    return folder


def make_sources(tmp_path, laps=None):
    raw = tmp_path / "laps.parquet"
    (make_laps() if laps is None else laps).to_parquet(raw, index=False)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"path": "laps.parquet", "sha256": digest}]}))
    teams = pd.DataFrame(
        [
            (race, d, DRIVERS[d], TEAMS[d], TEAMS[d])
            for race in [*RACES, "2025_12_R"]
            for d in DRIVERS
        ],
        columns=["race_id", "driver_number", "driver_id", "constructor_id", "team_id"],
    )
    teams.to_csv(tmp_path / "driver-team.csv", index=False)
    meta = tmp_path / "exp2-metadata.json"
    meta.write_text(json.dumps({"event_names": {r: f"GP {r}" for r in RACES}}))
    circuits = make_circuits(tmp_path / "circuits")
    return {
        "circuits": circuits,
        "exp2_meta": meta,
        "raw_laps": raw,
        "manifest": manifest,
        "driver_team": tmp_path / "driver-team.csv",
        "commit": "test",
    }


def export(tmp_path, name="out", laps=None):
    sources = make_sources(tmp_path, laps)
    meta = export_replay(output_dir=tmp_path / name, **sources)
    return pd.read_parquet(tmp_path / name / "laps.parquet"), meta


def driver(rows, race, number):
    return rows[(rows.race_id == race) & (rows.driver_number == number)].set_index("lap_number")


def test_race_filter_and_start_time(tmp_path):
    rows, meta = export(tmp_path)
    assert sorted(rows.race_id.unique()) == RACES == meta["races"]
    assert meta["race_start_s"] == {race: 100.0 for race in RACES}
    assert meta["event_names"] == {r: f"GP {r}" for r in RACES}
    ver = driver(rows, RACES[0], "1")
    assert ver.lap_start_s.tolist() == [100.0, 190.0, 280.0, 375.0]


def test_missing_lap_time_falls_back_to_previous_lap_end(tmp_path):
    rows, meta = export(tmp_path)
    ham = driver(rows, RACES[0], "44")
    assert ham.loc[3, "lap_time_s"] == pytest.approx(93.5)
    assert ham.loc[3, "lap_start_s"] == 283.0
    assert meta["lap_time_fallbacks"] == [
        {"race_id": race, "driver_number": "44", "lap_number": 3, "lap_time_s": 93.5}
        for race in RACES
    ]


def test_retirement_drops_generated_laps(tmp_path):
    rows, meta = export(tmp_path)
    assert driver(rows, RACES[0], "44").index.max() == 3
    assert meta["dropped_generated_laps"] == [
        {"race_id": race, "driver_number": "44", "lap_number": 4} for race in RACES
    ]


def test_pit_windows(tmp_path):
    rows, _ = export(tmp_path)
    ver = driver(rows, RACES[0], "1")
    assert (ver.loc[2, "pit_lane_from_s"], ver.loc[2, "pit_lane_to_s"]) == (275.0, 295.0)
    assert ver.pit_lane_from_s.notna().sum() == 1
    assert (ver.loc[2, "pit_in_s"], ver.loc[3, "pit_out_s"]) == (275.0, 295.0)
    sai = driver(rows, RACES[0], "55")  # pit-lane start: from the race start
    assert (sai.loc[1, "pit_lane_from_s"], sai.loc[1, "pit_lane_to_s"]) == (100.0, 112.0)


def test_retiring_in_the_pit_lane_keeps_both_stays(tmp_path):
    laps = make_laps()
    last = (laps.DriverNumber == "1") & (laps.LapNumber == 4)
    laps.loc[last, "PitInTime"] = 460.0
    rows, _ = export(tmp_path, laps=laps)
    ver = driver(rows, RACES[0], "1")
    assert (ver.loc[2, "pit_lane_from_s"], ver.loc[2, "pit_lane_to_s"]) == (275.0, 295.0)
    assert (ver.loc[4, "pit_lane_from_s"], ver.loc[4, "pit_lane_to_s"]) == (460.0, 465.0)


def test_labels_and_teams(tmp_path):
    rows, meta = export(tmp_path)
    first = rows[rows.lap_number == 1].set_index("driver_number")
    assert first.loc["1", "label"].tolist() == ["VER", "VER"]
    assert first.loc["55", "label"].iloc[0] == "SAI"
    assert first.loc["44", "team_id"].iloc[0] == "ferrari"
    assert meta["label_clashes"] == {}
    assert label("max-verstappen") == "VER"
    found, clashes = labels({"1": "max-verstappen", "33": "jos-verstappen", "4": "lando-norris"})
    assert found == {"1": "VER1", "33": "VER33", "4": "NOR"} and clashes == ["VER"]


def test_export_is_reproducible_and_recorded(tmp_path):
    _, first = export(tmp_path, "a")
    export(tmp_path, "b")
    a, b = tmp_path / "a", tmp_path / "b"
    assert (a / "laps.parquet").read_bytes() == (b / "laps.parquet").read_bytes()
    assert (a / "metadata.json").read_bytes() == (b / "metadata.json").read_bytes()
    digest = hashlib.sha256((a / "laps.parquet").read_bytes()).hexdigest()
    assert first["payload_sha256"]["laps.parquet"] == digest
    assert first["payload_bytes"]["laps.parquet"] == (a / "laps.parquet").stat().st_size
    assert {"laps.parquet", "driver-team.csv", "exp2/metadata.json"} < set(first["source_sha256"])
    assert set(first["payload_sha256"]) == {"laps.parquet", "circuits.json"}


def test_refuses_a_race_outside_the_test_block(tmp_path):
    with pytest.raises(ValueError, match="Not an experiment 2 test race"):
        export_replay(races=["2025_12_R"], output_dir=tmp_path / "out", **make_sources(tmp_path))
    assert not (tmp_path / "out").exists()


def test_refuses_a_changed_source(tmp_path):
    sources = make_sources(tmp_path)
    make_laps().iloc[:-1].to_parquet(sources["raw_laps"], index=False)
    with pytest.raises(ValueError, match="data-v1 manifest"):
        export_replay(output_dir=tmp_path / "out", **sources)


def test_projection_and_rotation_start_at_the_start_point():
    flat = project(SQUARE)
    assert flat[1] == pytest.approx([0.01, 0.0])  # cos(0) = 1 at the equator
    ring = orient(flat, 1)
    assert len(ring) == 4 and ring[0] == pytest.approx([0.01, 0.0])
    assert ring[1] == pytest.approx([0.01, 0.01])  # as listed
    back = orient(flat, 1, reverse=True)
    assert back[0] == pytest.approx([0.01, 0.0]) and back[1] == pytest.approx([0.0, 0.0])
    with pytest.raises(ValueError, match="outside the outline"):
        orient(flat, 4)


def test_projection_uses_the_mean_latitude():
    flat = project([[10.0, 60.0], [11.0, 60.0]])
    assert flat[1, 0] - flat[0, 0] == pytest.approx(0.5)  # cos(60 degrees)


def test_fit_keeps_the_aspect_ratio_and_flips_y():
    box = fit(np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]), (800, 400), 0)
    assert box[0] == pytest.approx([0, 400]) and box[2] == pytest.approx([800, 0])


def test_arc_length_placement():
    ring = orient(project(SQUARE), 0)
    assert point_at(ring, 0) == pytest.approx(ring[0])
    assert point_at(ring, 0.5) == pytest.approx([0.01, 0.01])  # half of the perimeter
    assert point_at(ring, 0.125) == pytest.approx([0.005, 0.0])
    loop = resample(ring, 8)
    assert loop[0] == pytest.approx(ring[0]) and loop[4] == pytest.approx([0.01, 0.01])


def test_outlines_follow_the_start_finish_entries(tmp_path):
    outlines, hashes = circuit_outlines(RACES, make_circuits(tmp_path))
    first = outlines[RACES[0]]
    assert first["name"] == f"Ring {RACES[0]}" and len(first["points"]) == 400
    assert len(first["pit"]) == 2 and "start_finish.json" in hashes


def test_refuses_a_changed_outline(tmp_path):
    folder = make_circuits(tmp_path)
    path = folder / f"c-{RACES[0]}.geojson"
    path.write_text(path.read_text().replace("0.01", "0.02", 1))
    with pytest.raises(ValueError, match="circuit manifest"):
        circuit_outlines(RACES, folder)


def test_every_test_race_has_an_outline_and_a_start_finish_entry():
    races = json.loads(open("demo/exp2/metadata.json").read())["event_names"]
    entries = json.loads(open("assets/circuits/start_finish.json").read())["circuits"]
    manifest = json.loads(open("assets/circuits/manifest.json").read())
    assert sorted(manifest["races"]) == sorted(races)
    for circuit in manifest["races"].values():
        assert entries[circuit]["direction"] in ("as_listed", "reversed")
    outlines, _ = circuit_outlines(sorted(races), "assets/circuits")  # checks every hash
    assert len(outlines) == 11
