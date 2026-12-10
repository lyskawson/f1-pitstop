"""Export the race-replay pack (demo/replay/) for the dashboard's fifth tab.

Reads files only: the raw v1 laps of the 11 test races named in demo/exp2/metadata.json and
the driver-team manifest, and the circuit outlines of assets/circuits/. One row per driver and
recorded lap, with lap end times, pit-lane windows and track status, plus one outline per
race. Nothing is trained or scored. Times are seconds of session time; the replay draws a car
between its previous and its current lap end.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.dashboard_packs import _dump, _sha256, code_commit

PAYLOAD = ("laps.parquet", "circuits.json")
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


# Circuit outlines ------------------------------------------------------------------------------

BOX = (800.0, 400.0)  # SVG view box of the player's track
MARGIN = 30.0
SAMPLES = 400  # points per lap, evenly spaced by arc length
PIT_SPAN = (-0.04, 0.01)  # schematic pit lane, in laps before/after the start/finish line
PIT_OFFSET = 18.0  # distance of the pit lane from the start/finish straight (SVG units)


def project(coords):
    """Longitude/latitude to flat x (east) / y (north), equirectangular at the mean latitude."""
    lon, lat = np.asarray(coords, dtype="float64").T
    scale = np.cos(np.radians(lat.mean()))
    return np.column_stack([lon * scale, lat])


def orient(points, start, reverse=False):
    """The closed outline as an open ring that starts at `start`, in driving direction."""
    points = np.asarray(points, dtype="float64")
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    if not 0 <= start < len(points):
        raise ValueError(f"start index {start} outside the outline")
    ring = np.roll(points, -start, axis=0)
    return np.concatenate([ring[:1], ring[:0:-1]]) if reverse else ring


def level(ring):
    """Rotate the ring so that its long axis is horizontal (a rotation, never a mirror)."""
    centred = ring - ring.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))
    axis = vectors[:, -1] * (1 if vectors[0, -1] >= 0 else -1)
    cos, sin = axis
    return centred @ np.array([[cos, -sin], [sin, cos]])


def fit(ring, box=BOX, margin=MARGIN):
    """Scale and centre into the SVG box keeping the aspect ratio; SVG y points down."""
    ring = ring * [1, -1]
    low, high = ring.min(axis=0), ring.max(axis=0)
    scale = min((box[0] - 2 * margin) / (high - low)[0], (box[1] - 2 * margin) / (high - low)[1])
    return (ring - (low + high) / 2) * scale + np.asarray(box) / 2


def point_at(ring, fraction):
    """The point at `fraction` of the closed ring's length from its first point."""
    closed = np.concatenate([ring, ring[:1]])
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    target = (fraction % 1) * lengths[-1]
    i = min(int(np.searchsorted(lengths, target, side="right")) - 1, len(ring) - 1)
    share = (target - lengths[i]) / (lengths[i + 1] - lengths[i])
    return closed[i] + share * (closed[i + 1] - closed[i])


def resample(ring, n=SAMPLES):
    """n points evenly spaced by arc length; the first is the ring's first point."""
    return np.array([point_at(ring, k / n) for k in range(n)])


def pit_lane(loop):
    """A straight segment beside the start/finish line, on the side away from the centre.

    It runs mostly before the line, so it stays beside the straight even where turn 1 is close.
    """
    start = loop[0]
    tangent = loop[1] - loop[-1]
    tangent /= np.hypot(*tangent)
    normal = np.array([-tangent[1], tangent[0]])
    if np.dot(normal, start - loop.mean(axis=0)) < 0:
        normal = -normal
    length = np.hypot(*np.diff(np.concatenate([loop, loop[:1]]), axis=0).T).sum()
    middle = start + PIT_OFFSET * normal
    return np.array([middle + span * length * tangent for span in PIT_SPAN])


def circuit_outlines(races, folder):
    """{race: outline} for the player, after checking every file against the manifest."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    entries = json.loads((folder / "start_finish.json").read_text())["circuits"]
    outlines, hashes = {}, {}
    for race in races:
        if race not in manifest["races"]:
            raise ValueError(f"No circuit outline for {race}")
        circuit = manifest["races"][race]
        path = folder / f"{circuit}.geojson"
        if _sha256(path) != manifest["sha256"][path.name]:
            raise ValueError(f"{path.name} does not match the circuit manifest")
        if circuit not in entries:
            raise ValueError(f"No start/finish entry for {circuit}")
        entry = entries[circuit]
        feature = json.loads(path.read_text())["features"][0]
        ring = orient(
            project(feature["geometry"]["coordinates"]),
            entry["start_index"],
            entry["direction"] == "reversed",
        )
        loop = resample(fit(level(ring)))
        outlines[race] = {
            "circuit": circuit,
            "name": feature["properties"]["Name"],
            "points": loop.round(1).tolist(),
            "pit": pit_lane(loop).round(1).tolist(),
        }
        hashes[path.name] = manifest["sha256"][path.name]
    hashes["start_finish.json"] = _sha256(folder / "start_finish.json")
    hashes["circuits/manifest.json"] = _sha256(folder / "manifest.json")
    return outlines, hashes


def preview_svg(outline, title):
    """A still check image: outline, pit lane, start/finish line and driving direction."""
    loop, (a, b) = np.asarray(outline["points"]), outline["pit"]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in loop)
    start, ahead = loop[0], loop[12]
    tangent = (ahead - start) / np.hypot(*(ahead - start))
    normal = np.array([-tangent[1], tangent[0]])
    line = [start - 16 * normal, start + 16 * normal]
    tip = start + 60 * tangent
    wing = [tip - 14 * tangent + 8 * normal, tip - 14 * tangent - 8 * normal]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BOX[0]:.0f} {BOX[1] + 40:.0f}" '
        f'width="{BOX[0]:.0f}" height="{BOX[1] + 40:.0f}" font-family="sans-serif">'
        f'<rect width="100%" height="100%" fill="#fff"/>'
        f'<text x="20" y="{BOX[1] + 28:.0f}" font-size="16">{title}</text>'
        f'<polygon points="{path}" fill="none" stroke="#c9ccd3" stroke-width="14"/>'
        f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#e3e5ea" '
        'stroke-width="8"/>'
        f'<line x1="{line[0][0]:.1f}" y1="{line[0][1]:.1f}" x2="{line[1][0]:.1f}" '
        f'y2="{line[1][1]:.1f}" stroke="#262730" stroke-width="4"/>'
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{tip[0]:.1f}" y2="{tip[1]:.1f}" '
        'stroke="#d62728" stroke-width="3"/>'
        f'<polygon points="{tip[0]:.1f},{tip[1]:.1f} {wing[0][0]:.1f},{wing[0][1]:.1f} '
        f'{wing[1][0]:.1f},{wing[1][1]:.1f}" fill="#d62728"/></svg>\n'
    )


def export_replay(
    races=None,
    exp2_meta="demo/exp2/metadata.json",
    raw_laps="data/raw/v1/laps.parquet",
    manifest="data/raw/v1/manifest.json",
    driver_team="manifests/driver-team-v1.csv",
    circuits="assets/circuits",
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
    outlines, outline_hashes = circuit_outlines(races, circuits)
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
        "lap the car enters the pit lane (the lap it leaves it for a pit-lane start)",
        "circuits": "circuits.json: per race, the bacinger/f1-circuits outline projected "
        "(equirectangular at the mean latitude), started at the start/finish point and turned "
        "to the driving direction of assets/circuits/start_finish.json, rotated so its long "
        f"axis is horizontal, fitted into a {BOX[0]:.0f}x{BOX[1]:.0f} SVG box and resampled to "
        f"{SAMPLES} points evenly spaced by arc length; pit is a schematic straight segment "
        "beside the start/finish line",
        "source_sha256": {
            "laps.parquet": _sha256(raw_laps),
            Path(driver_team).name: _sha256(driver_team),
            "exp2/metadata.json": _sha256(exp2_meta),
        }
        | outline_hashes,
        "export_git_commit": commit,
    }
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "laps.parquet", index=False, compression="zstd")
    _dump(out / "circuits.json", outlines)
    meta["payload_bytes"] = {name: (out / name).stat().st_size for name in PAYLOAD}
    if sum(meta["payload_bytes"].values()) > MAX_BYTES:
        raise ValueError(f"The replay pack is larger than {MAX_BYTES} bytes")
    meta["payload_sha256"] = {name: _sha256(out / name) for name in PAYLOAD}
    _dump(out / "metadata.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", help="also write one SVG check image per circuit here")
    args = parser.parse_args()
    meta = export_replay()
    print(json.dumps({k: meta[k] for k in ("payload_sha256", "payload_bytes")}, indent=2))
    if args.previews:
        folder = Path(args.previews)
        folder.mkdir(parents=True, exist_ok=True)
        outlines = json.loads(Path("demo/replay/circuits.json").read_text())
        for race, outline in outlines.items():
            title = f"{meta['event_names'][race]} ({outline['name']}): start/finish and direction"
            (folder / f"{outline['circuit']}.svg").write_text(preview_svg(outline, title))


if __name__ == "__main__":
    main()
