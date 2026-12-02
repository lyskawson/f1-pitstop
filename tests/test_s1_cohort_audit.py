from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest
from test_features import lap_counts, synthetic_race

from pitstop.splits import build_split_manifest

AUDIT = run_path(str(Path(__file__).resolve().parents[1] / "notebooks/s1_cohort_audit.py"))
ROSTER_COLUMNS = AUDIT["ROSTER_COLUMNS"]
cohort_audit = AUDIT["cohort_audit"]
rank_candidates = AUDIT["rank_candidates"]
validate_roster = AUDIT["validate_roster"]


def test_rank_prefers_races_then_positives_then_rows_then_ids():
    def row(driver, races, stops, samples):
        return dict(
            driver_id=driver,
            team_id="team",
            usable_races=races,
            positive_stops=stops,
            usable_rows=samples,
        )

    candidates = [
        row("b", 3, 5, 120),
        row("a", 3, 5, 120),
        row("c", 3, 5, 121),
        row("d", 3, 6, 100),
        row("e", 4, 4, 100),
        row("f", 2, 20, 200),
    ]
    assert [row["driver_id"] for row in rank_candidates(candidates)] == list("edcabf")


def test_roster_requires_unique_race_car_keys_and_consistent_team_alias():
    race = "2024_01_R"
    roster = pd.DataFrame(
        [("2024_01_R", "10", "driver", "rb", "racing-bulls")], columns=ROSTER_COLUMNS
    )
    validate_roster(roster, [race])
    with pytest.raises(ValueError, match="unique race/car keys"):
        validate_roster(pd.concat([roster, roster]), [race])
    with pytest.raises(ValueError, match="team alias"):
        validate_roster(roster.assign(team_id="red-bull"), [race])


def test_audit_uses_training_laps_and_checks_future_grid_only():
    train, excluded, val, test = ("2022_01_R", "2024_01_R", "2025_01_R", "2025_13_R")
    events = [
        {
            "race_id": race,
            "season": int(race[:4]),
            "round_number": int(race[5:7]),
            "session": "R",
            "special_tyre_rule": False,
        }
        for race in (train, excluded, val, test)
    ]
    splits = build_split_manifest(events)
    first = synthetic_race(train, n_laps=30, n_drivers=2)
    second = synthetic_race(excluded, n_laps=30, n_drivers=2)
    second.loc[second.index[0], "TrackStatus"] = "5"
    roster = pd.DataFrame(
        [
            (train, "10", "a", "mclaren", "mclaren"),
            (train, "11", "b", "mclaren", "mclaren"),
            (excluded, "10", "a", "mercedes", "mercedes"),
            (excluded, "11", "b", "mclaren", "mclaren"),
            (val, "4", "a", "mclaren", "mclaren"),  # same driver, new car number
            (test, "4", "a", "mercedes", "mercedes"),  # different team, same driver
        ],
        columns=ROSTER_COLUMNS,
    )
    laps = pd.concat([first, second])
    counts = [lap_counts(train, ((0, 30),))]
    result = cohort_audit(laps, events, counts, splits, roster)
    assert result["recommended"] == {"driver_id": "a", "team_id": "mclaren"}
    assert result["v1_held_out_grid_participation_only"] == {"val": [val], "test": []}
    a, b, transfer = result["candidates"]
    assert a["usable_races"] == 1 and a["positive_stops"] == 1
    assert a["other_team_grid_entries"] == 1
    assert a["label_omissions"] == {"missing_target_lap": 1}
    assert b["omitted_d3_rows"] == 30 and b["race_exclusions"] == {"red_flag": 1}
    assert transfer["team_id"] == "mercedes" and transfer["usable_rows"] == 0
    assert result["context_checks"]["focal_usable_rows_changed_by_driver_only_input"]["gap_behind"]
    with pytest.raises(ValueError, match="exactly the training races"):
        cohort_audit(pd.concat([laps, first.assign(race_id=test)]), events, counts, splits, roster)
    with pytest.raises(ValueError, match="Unmapped training"):
        cohort_audit(laps, events, counts, splits, roster.iloc[1:])
