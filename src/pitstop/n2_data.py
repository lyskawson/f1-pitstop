"""N2 race-situation inputs for every driver, relative to that driver at cutoff T = Time(t).

The S3 definitions (`s3_data.traffic_context`) with the nearby radius k as a parameter:

- `position_gain`: position at lap t-1 minus position at lap t (0 when either is unknown);
- `nearby_rival_pits_2_k`: distinct non-teammates whose real pit entry is in (T(t-2), T],
  whose in-lap has finished by T, and whose position differs from the driver's by at most k,
  both read from each car's latest real completed lap at or before the entry.

The S3 module is frozen, so this module reuses its helpers and repeats only the loop.
"""

import numpy as np
import pandas as pd

from pitstop.contracts import KEY
from pitstop.s3_data import _position_at, _position_lookup, _valid

PAIR = list(KEY[:2])
GAIN = "position_gain"


def nearby_name(radius):
    return f"nearby_rival_pits_2_k{radius}"


def added_inputs(radius):
    """The two N2 inputs appended to the 15 v1 inputs for one radius."""
    return (GAIN, nearby_name(radius))


def _driver_rows(race, driver, own, rivals, lookup, radii):
    """One row per real completed lap of `driver`, as in S3 but for several radii at once."""
    if not np.isfinite(own.Time).all():
        raise ValueError(f"Unresolved N2 cutoff: {race}, car {driver}")
    by_lap = own.set_index("LapNumber")
    rows = []
    for lap, cutoff, position in own[["LapNumber", "Time", "Position"]].itertuples(
        index=False, name=None
    ):
        low = by_lap.Time.get(lap - 2, np.nan) if lap > 2 else -np.inf
        if not np.isfinite(low) and lap > 2:
            raise ValueError(f"Unresolved N2 window: {race}, car {driver}, lap {lap}")
        previous = np.nan
        if by_lap.Time.get(lap - 1, np.inf) <= cutoff:
            previous = by_lap.Position[lap - 1]
        observed = _valid(previous) and _valid(position)
        gain = previous - position if observed else 0.0
        window = rivals.loc[
            rivals.PitInTime.gt(low) & rivals.PitInTime.le(cutoff) & rivals.Time.le(cutoff)
        ]
        near = {radius: set() for radius in radii}
        unavailable = 0
        for rival, entry in window[["DriverNumber", "PitInTime"]].itertuples(
            index=False, name=None
        ):
            own_place = _position_at(lookup, driver, entry)
            rival_place = _position_at(lookup, rival, entry)
            if not (_valid(own_place) and _valid(rival_place)):
                unavailable += 1
                continue
            for radius in radii:
                if abs(own_place - rival_place) <= radius:
                    near[radius].add(rival)
        counts = [float(len(near[radius])) for radius in radii]
        rows.append((race, driver, lap, float(gain), *counts, observed, len(window), unavailable))
    return rows


def race_situation(laps, roster, pairs, radii=(2, 3)):
    """N2 inputs for every real completed lap of each (race_id, driver_number) in `pairs`.

    `laps` holds the full field of each race (every car, not only the pairs), so rival entries
    and positions come from all cars. Teammates are race-local, from the roster.
    """
    real = laps.loc[~laps.FastF1Generated & np.isfinite(laps.Time)]
    teams = roster.set_index(PAIR).team_id
    wanted = pairs.groupby("race_id").driver_number.apply(set).to_dict()
    rows = []
    for race, field in real.groupby("race_id", sort=True):
        if race not in wanted:
            continue
        lookup = _position_lookup(field)
        team_of = teams.loc[race]
        entries = field.loc[field.PitInTime.notna()]
        own_laps = {
            driver: own.sort_values("LapNumber")
            for driver, own in laps.loc[laps.race_id.eq(race) & ~laps.FastF1Generated].groupby(
                "DriverNumber"
            )
        }
        for driver in sorted(wanted[race]):
            team = team_of[driver]
            team_cars = set(team_of.index[team_of.eq(team)])
            rivals = entries.loc[~entries.DriverNumber.isin(team_cars | {driver})]
            rows += _driver_rows(race, driver, own_laps[driver], rivals, lookup, radii)
    columns = [*KEY, GAIN, *map(nearby_name, radii)]
    columns += ["gain_observed", "nearby_candidates", "nearby_unavailable"]
    return pd.DataFrame(rows, columns=columns)
