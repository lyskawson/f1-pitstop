"""S3 causal inputs: confirmed own tyre-change history and nearby rival pit entries."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.contracts import FEATURES, KEY, RAW_KEY
from pitstop.labels import LABELS, _label_reasons
from pitstop.s2_data import verify_hashes

PAIR = list(KEY[:2])
HISTORY = ("confirmed_changes", "laps_since_change")
TRAFFIC = ("position_gain", "nearby_rival_pits_2")
BUNDLES = {"history17": (*FEATURES, *HISTORY), "traffic17": (*FEATURES, *TRAFFIC)}
BLOCKS = ("fit", "selection")
CHANGE_REASONS = tuple(reason for reason, label in LABELS.items() if label == 1)
NEARBY_PLACES = 2
TYRE_FIELDS = ["Time", "Compound", "TyreLife", "Stint"]


def pit_visits(laps):
    """Classify every real pit entry with the D2 tyre rules and time its confirmation.

    A visit is the real in-lap L with a pit entry. It supports a tyre change only when the
    exact real out-lap L+1 and both laps' tyre measurements pass the D2 change rules. The
    evidence is complete when the out-lap row is complete, so `confirmed_at` is Time(L+1).
    Every other visit keeps its D2 reason and never enters the confirmed history.
    """
    real = laps.loc[~laps.FastF1Generated]
    entries = real.loc[real.PitInTime.notna(), [*RAW_KEY, "PitInTime", *TYRE_FIELDS]]
    entries = entries.rename(columns={f: f"{f}_in" for f in ["PitInTime", *TYRE_FIELDS]})
    exits = real[[*RAW_KEY, "PitOutTime", *TYRE_FIELDS]].rename(
        columns={f: f"{f}_out" for f in ["PitOutTime", *TYRE_FIELDS]}
    )
    exits["LapNumber"] -= 1
    exits["has_out_lap"] = True
    visits = entries.merge(exits, on=list(RAW_KEY), how="left", validate="one_to_one")
    visits["has_in_lap"] = True
    visits["has_out_lap"] = visits.has_out_lap.eq(True)
    visits["transit_source"] = pd.array([pd.NA] * len(visits), dtype="string")
    visits["reason_code"] = _label_reasons(visits) if len(visits) else []
    timed = np.isfinite(visits.Time_in) & np.isfinite(visits.Time_out)
    visits["confirmed"] = visits.reason_code.isin(CHANGE_REASONS) & timed
    visits["confirmed_at"] = visits.Time_out.where(visits.confirmed)
    visits = visits.rename(
        columns={"DriverNumber": "driver_number", "LapNumber": "in_lap", "PitInTime_in": "entry"}
    )
    return visits.sort_values(["race_id", "driver_number", "in_lap"], ignore_index=True)


def _own_laps(laps, race, driver):
    own = laps.loc[laps.race_id.eq(race) & laps.DriverNumber.eq(driver) & ~laps.FastF1Generated]
    own = own.sort_values("LapNumber")
    if not np.isfinite(own.Time).all():
        raise ValueError(f"Unresolved S3 cutoff: {race}, car {driver}")
    return own


def stop_history(laps, focal):
    """Count confirmed changes whose out-lap has finished by T and laps since the latest in-lap."""
    visits = pit_visits(laps)
    confirmed = visits.loc[visits.confirmed]
    rows = []
    for race, driver in focal[PAIR].itertuples(index=False, name=None):
        own = _own_laps(laps, race, driver)
        done = confirmed.loc[confirmed.race_id.eq(race) & confirmed.driver_number.eq(driver)]
        for lap, cutoff in own[["LapNumber", "Time"]].itertuples(index=False, name=None):
            seen = done.loc[done.confirmed_at.le(cutoff)]
            since = lap - seen.in_lap.max() if len(seen) else 0
            rows.append((race, driver, lap, float(len(seen)), float(since)))
    return pd.DataFrame(rows, columns=[*KEY, *HISTORY])


def _valid(position):
    return np.isfinite(position) and position >= 1


def _position_lookup(field):
    """Map each car to its completed real laps so a position can be read as of a session time."""
    lookup = {}
    for driver, rows in field.sort_values("Time").groupby("DriverNumber"):
        lookup[driver] = (rows.Time.to_numpy(), rows.Position.to_numpy())
    return lookup


def _position_at(lookup, driver, time):
    times, positions = lookup.get(driver, (np.array([]), np.array([])))
    index = np.searchsorted(times, time, side="right") - 1
    return positions[index] if index >= 0 else np.nan


def traffic_context(laps, roster, focal):
    """Position gain since the exact previous lap and nearby non-teammate pit entries.

    A rival entry counts when PitInTime is in (T(t-2), T], its real in-lap has finished by T,
    the rival is not a race-local teammate, and both cars' positions from their latest real
    completed laps at or before the entry differ by at most NEARBY_PLACES. Entries without
    both positions are excluded and counted in `nearby_unavailable`.
    """
    real = laps.loc[~laps.FastF1Generated & np.isfinite(laps.Time)]
    rows = []
    for race, driver, team in focal[[*PAIR, "team_id"]].itertuples(index=False, name=None):
        field = real.loc[real.race_id.eq(race)]
        team_cars = set(
            roster.loc[roster.race_id.eq(race) & roster.team_id.eq(team), "driver_number"]
        )
        rivals = field.loc[~field.DriverNumber.isin(team_cars | {driver}) & field.PitInTime.notna()]
        lookup = _position_lookup(field)
        own = _own_laps(laps, race, driver)
        by_lap = own.set_index("LapNumber")
        for lap, cutoff, position in own[["LapNumber", "Time", "Position"]].itertuples(
            index=False, name=None
        ):
            low = by_lap.Time.get(lap - 2, np.nan) if lap > 2 else -np.inf
            if not np.isfinite(low) and lap > 2:
                raise ValueError(f"Unresolved S3 window: {race}, car {driver}, lap {lap}")
            previous = np.nan
            if by_lap.Time.get(lap - 1, np.inf) <= cutoff:
                previous = by_lap.Position[lap - 1]
            gain = previous - position if _valid(previous) and _valid(position) else 0.0
            window = rivals.loc[
                rivals.PitInTime.gt(low) & rivals.PitInTime.le(cutoff) & rivals.Time.le(cutoff)
            ]
            near, unavailable = set(), 0
            for rival, entry in window[["DriverNumber", "PitInTime"]].itertuples(
                index=False, name=None
            ):
                own_place = _position_at(lookup, driver, entry)
                rival_place = _position_at(lookup, rival, entry)
                if not (_valid(own_place) and _valid(rival_place)):
                    unavailable += 1
                elif abs(own_place - rival_place) <= NEARBY_PLACES:
                    near.add(rival)
            rows.append(
                (
                    race,
                    driver,
                    lap,
                    float(gain),
                    float(len(near)),
                    _valid(previous) and _valid(position),
                    len(window),
                    unavailable,
                )
            )
    columns = [*KEY, *TRAFFIC, "gain_observed", "nearby_candidates", "nearby_unavailable"]
    return pd.DataFrame(rows, columns=columns)


def s3_features(laps, roster, focal):
    """All four S3 inputs plus coverage columns for every real lap of the focal pairs."""
    history = stop_history(laps, focal)
    traffic = traffic_context(laps, roster, focal)
    return history.merge(traffic, on=list(KEY), validate="one_to_one")


def _rows_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def bundle_from_base(samples, matrix, features, name):
    """Append scaled S3 columns to exact S2 focal15 rows from the fit and selection blocks."""
    keep = samples.block.isin(BLOCKS).to_numpy()
    rows = samples.loc[keep].reset_index(drop=True)
    added = list(BUNDLES[name][len(FEATURES) :])
    values = rows[list(KEY)].merge(features, on=list(KEY), how="left", validate="one_to_one")
    if values[added].isna().any().any():
        raise ValueError(f"S3 inputs are missing for frozen keys in {name}")
    fit = rows.block.eq("fit").to_numpy()
    std = values.loc[fit, added].std(ddof=0)
    scaling = {
        "columns": added,
        "mean": values.loc[fit, added].mean().tolist(),
        "scale": std.where(std > 0, 1.0).tolist(),
        "ddof": 0,
    }
    scaled = (values[added] - np.array(scaling["mean"])) / np.array(scaling["scale"])
    x = np.hstack([matrix[keep], scaled.to_numpy("float32")]).astype("float32")
    preprocess = {
        "feature_order": list(BUNDLES[name]),
        "base_bundle": "focal15",
        "fit_block": "fit",
        "fit_rows": int(fit.sum()),
        "fit_row_ids_sha256": hashlib.sha256(
            rows.loc[fit, "row_id"].to_numpy("<i8").tobytes()
        ).hexdigest(),
        "fit_keys_and_labels_sha256": _rows_hash(rows.loc[fit, [*KEY, "y"]]),
        "scaling": scaling,
    }
    return rows, x, preprocess


def write_bundle(output, samples, matrix, features, name):
    from pitstop.ingest import write_json

    folder = output / name
    folder.mkdir()
    rows, x, preprocess = bundle_from_base(samples, matrix, features, name)
    rows.to_parquet(folder / "samples.parquet", index=False)
    np.savez_compressed(folder / "tabular.npz", row_id=rows.row_id.to_numpy(), X=x)
    write_json(folder / "preprocess.json", preprocess)


def checked_bundle(root, payloads, samples, matrix, name):
    """Verify bytes, S2 keys and labels, the fit set, scaler and exact array alignment."""
    from pitstop.ingest import read_json

    root = Path(root)
    files = ("features.parquet", *(f"{name}/{f}" for f in ("samples.parquet", "tabular.npz")))
    files = (*files, f"{name}/preprocess.json")
    verify_hashes(root, {file: payloads[file] for file in files})
    features = pd.read_parquet(root / files[0])
    expected, expected_x, expected_scaler = bundle_from_base(samples, matrix, features, name)
    rows = pd.read_parquet(root / files[1])
    if not rows.equals(expected) or set(rows.block) != set(BLOCKS):
        raise ValueError(f"S3 keys, blocks or labels differ from frozen S2 rows for {name}")
    if read_json(root / files[3]) != expected_scaler:
        raise ValueError(f"S3 scaler differs from the declared training rows for {name}")
    with np.load(root / files[2], allow_pickle=False) as arrays:
        row_ids, x = arrays["row_id"], arrays["X"]
    if (
        row_ids.dtype != np.int64
        or not np.array_equal(row_ids, rows.row_id)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.array_equal(x, expected_x)
        or not np.array_equal(x[:, : len(FEATURES)], matrix[samples.block.isin(BLOCKS)])
    ):
        raise ValueError(f"S3 row alignment or scaled inputs differ for {name}")
    return rows, x
