"""Export the race-replay pack (demo/replay/) for the dashboard's fifth tab.

Reads files only: the raw v1 laps of the 11 test races named in demo/exp2/metadata.json and
the driver-team manifest. One row per driver and recorded lap, with lap end times, pit-lane
windows and track status. Nothing is trained or scored. Times are seconds of session time;
the replay draws a car between its previous and its current lap end.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.dashboard_packs import _dump, _sha256, code_commit

PAYLOAD = ("laps.parquet",)
MAX_BYTES = 3_000_000
SUFFIXES = {"jr", "sr"}
COLUMNS = [
    "race_id",
    "driver_number",
    "driver_id",
    "team_id",
    "label",
    "lap_number",
    "time_s",
    "lap_time_s",
    "lap_start_s",
    "position",
    "pit_in_s",
    "pit_out_s",
    "pit_lane_from_s",
    "pit_lane_to_s",
    "compound",
    "track_status",
]


def label(driver_id):
    """Three-letter label from the family name: max-verstappen -> VER, carlos-sainz-jr -> SAI."""
    parts = [p for p in driver_id.split("-") if p not in SUFFIXES]
    return parts[-1][:3].upper()


def labels(drivers):
    """{driver_number: label} for one race; a clash gets the driver number appended."""
    found = {number: label(driver_id) for number, driver_id in drivers.items()}
    counts = pd.Series(found).value_counts()
    clashes = sorted(counts[counts > 1].index)
    for number, text in found.items():
        if text in clashes:
            found[number] = f"{text}{number}"
    return found, clashes


def source_laps(raw_laps, manifest, races):
    """Raw laps of the given races, after checking the file against the data-v1 manifest."""
    expected = {f["path"]: f["sha256"] for f in json.loads(Path(manifest).read_text())["files"]}
    if _sha256(raw_laps) != expected["laps.parquet"]:
        raise ValueError("laps.parquet does not match the data-v1 manifest")
    return pd.read_parquet(raw_laps, filters=[("race_id", "in", list(races))])


def race_start(laps):
    """Earliest lap-1 start (Time - LapTime) of one race."""
    first = laps[(laps.LapNumber == 1) & laps.LapTime.notna()]
    if first.empty:
        raise ValueError(f"No lap-1 time in {laps.race_id.iloc[0]}")
    return float((first.Time - first.LapTime).min())


def driver_laps(laps, start):
    """One driver's recorded laps with filled lap times and pit-lane windows.

    A missing LapTime becomes the time since the previous lap end (or the race start on
    lap 1). A car is in the pit lane from PitInTime to the next PitOutTime; a PitOutTime
    without a PitInTime before it (pit-lane start, or a missing entry) opens at the previous
    lap end; a PitInTime without a later PitOutTime closes at the car's last lap end.
    """
    laps = laps.sort_values("LapNumber", ignore_index=True)
    numbers = laps.LapNumber.to_numpy()
    if numbers[0] != 1 or not np.array_equal(numbers, np.arange(1, len(numbers) + 1)):
        raise ValueError("Laps are not contiguous from lap 1")
    ends = laps.Time.to_numpy(dtype="float64")
    previous = np.concatenate([[start], ends[:-1]])
    filled = laps.LapTime.isna().to_numpy()
    lap_time = np.where(filled, ends - previous, laps.LapTime.to_numpy(dtype="float64"))
    lane_from = np.full(len(laps), np.nan)
    lane_to = np.full(len(laps), np.nan)
    entry = None  # lap index of an open pit-lane stay
    for i, (pit_in, pit_out) in enumerate(zip(laps.PitInTime, laps.PitOutTime, strict=True)):
        if pd.notna(pit_out):
            if entry is None:
                entry, lane_from[i] = i, previous[i]
            lane_to[entry] = pit_out
            entry = None
        if pd.notna(pit_in):
            entry, lane_from[i] = i, pit_in
    if entry is not None:
        lane_to[entry] = ends[-1]
    return laps.assign(
        lap_time_s=lap_time,
        lap_start_s=previous,
        pit_lane_from_s=lane_from,
        pit_lane_to_s=lane_to,
        filled=filled,
    )


def replay_rows(laps, teams):
    """Rows of the pack, race start times, fallbacks, dropped laps and label clashes."""
    generated = laps.loc[laps.FastF1Generated, ["race_id", "DriverNumber", "LapNumber"]]
    laps = laps.loc[~laps.FastF1Generated]
    parts, starts, clashes = [], {}, {}
    for race, race_laps in laps.groupby("race_id", sort=True):
        starts[race] = round(race_start(race_laps), 3)
        roster = teams[teams.race_id == race].set_index("driver_number")
        missing = set(race_laps.DriverNumber) - set(roster.index)
        if missing:
            raise ValueError(f"No team for drivers {sorted(missing)} in {race}")
        names, clash = labels(roster.driver_id.to_dict())
        if clash:
            clashes[race] = clash
        for driver, group in race_laps.groupby("DriverNumber", sort=False):
            part = driver_laps(group, starts[race])
            part["driver_id"] = roster.driver_id[driver]
            part["team_id"] = roster.team_id[driver]
            part["label"] = names[driver]
            parts.append(part)
    rows = pd.concat(parts, ignore_index=True).rename(
        columns={
            "DriverNumber": "driver_number",
            "LapNumber": "lap_number",
            "Time": "time_s",
            "Position": "position",
            "PitInTime": "pit_in_s",
            "PitOutTime": "pit_out_s",
            "Compound": "compound",
            "TrackStatus": "track_status",
        }
    )
    fallbacks = [
        {
            "race_id": r.race_id,
            "driver_number": r.driver_number,
            "lap_number": int(r.lap_number),
            "lap_time_s": round(float(r.lap_time_s), 3),
        }
        for r in rows[rows.filled].itertuples()
    ]
    rows = rows.sort_values(
        ["race_id", "driver_number", "lap_number"],
        key=lambda c: c.astype(int) if c.name == "driver_number" else c,
        ignore_index=True,
    )[COLUMNS]
    for column in COLUMNS[6:9] + COLUMNS[10:14]:
        rows[column] = rows[column].astype("float64").round(3)
    rows["lap_number"] = rows.lap_number.astype("int16")
    rows["position"] = rows.position.astype("Int8")
    for column in ("race_id", "driver_number", "driver_id", "team_id", "label"):
        rows[column] = rows[column].astype(str)
    rows["compound"] = rows.compound.astype("string")
    rows["track_status"] = rows.track_status.astype("string")
    dropped = [
        {"race_id": r.race_id, "driver_number": r.DriverNumber, "lap_number": int(r.LapNumber)}
        for r in generated.sort_values(["race_id", "LapNumber"]).itertuples()
    ]
    return rows, starts, fallbacks, dropped, clashes


def export_replay(
    races=None,
    exp2_meta="demo/exp2/metadata.json",
    raw_laps="data/raw/v1/laps.parquet",
    manifest="data/raw/v1/manifest.json",
    driver_team="manifests/driver-team-v1.csv",
    output_dir="demo/replay",
    commit=None,
):
    """The replay pack for the 11 test races of experiment 2 (or a subset of them)."""
    out = Path(output_dir)
    test = json.loads(Path(exp2_meta).read_text())["event_names"]
    races = sorted(test) if races is None else sorted(races)
    outside = [race for race in races if race not in test]
    if outside:
        raise ValueError(f"Not an experiment 2 test race: {outside}")
    commit = commit or code_commit(out)
    teams = pd.read_csv(driver_team, dtype=str)
    laps = source_laps(raw_laps, manifest, races)
    if sorted(laps.race_id.unique()) != races:
        raise ValueError("laps.parquet lacks a requested race")
    rows, starts, fallbacks, dropped, clashes = replay_rows(laps, teams)
    meta = {
        "pack": "race replay: raw v1 laps of the experiment 2 test races, all drivers",
        "races": races,
        "event_names": {race: test[race] for race in races},
        "race_start_s": starts,
        "lap_time_fallbacks": fallbacks,
        "dropped_generated_laps": dropped,
        "label_rule": "family name from driver_id without jr/sr, first three letters "
        "upper-case; a clash within a race appends the driver number",
        "label_clashes": clashes,
        "timing": "seconds of session time; race_start_s is the earliest lap-1 start "
        "(Time - LapTime); lap_start_s is the previous lap end (race start on lap 1); a "
        "missing LapTime is filled with lap end minus lap start and listed in "
        "lap_time_fallbacks; FastF1-generated laps are dropped, so a car disappears after "
        "its last real lap; pit_lane_from_s/pit_lane_to_s is a pit-lane stay, stored on the "
        "lap the car leaves the pit lane (or its last lap if it never leaves)",
        "source_sha256": {
            "laps.parquet": _sha256(raw_laps),
            Path(driver_team).name: _sha256(driver_team),
            "exp2/metadata.json": _sha256(exp2_meta),
        },
        "export_git_commit": commit,
    }
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "laps.parquet", index=False, compression="zstd")
    size = (out / "laps.parquet").stat().st_size
    if size > MAX_BYTES:
        raise ValueError(f"laps.parquet has {size} bytes, more than {MAX_BYTES}")
    meta["payload_bytes"] = {"laps.parquet": size}
    meta["payload_sha256"] = {name: _sha256(out / name) for name in PAYLOAD}
    _dump(out / "metadata.json", meta)
    return meta


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    meta = export_replay()
    print(json.dumps({k: meta[k] for k in ("payload_sha256", "payload_bytes")}, indent=2))


if __name__ == "__main__":
    main()
