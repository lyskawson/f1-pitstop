"""Reproduce the S1 cohort ranking from a verified snapshot and versioned grid roster."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from pitstop.contracts import FEATURES, KEY, RAW_KEY
from pitstop.features import FILLED, build_features
from pitstop.ingest import ROOT, file_record, read_json
from pitstop.labels import build_labels
from pitstop.splits import apply_exclusions, build_split_manifest

ROSTER = ROOT / "manifests/driver-team-v1.csv"
SPLITS = ROOT / "manifests/splits.json"
F1DB_SHA256 = "81141123c1df97c65a3fa676eff090599125dbf6dfb0e35978607a5cc5c65bad"
PAIR = list(KEY[:2])
IDENTITY = ["driver_id", "team_id"]
ROSTER_COLUMNS = [*PAIR, "driver_id", "constructor_id", "team_id"]
TEAM_IDS = {
    "alphatauri": "racing-bulls",
    "rb": "racing-bulls",
    "alfa-romeo": "sauber",
    "kick-sauber": "sauber",
}
MISSING_FIELDS = [*FILLED, "LapTime"]
RANK = ["usable_races", "positive_stops", "usable_rows"]


def build_roster(archive, events):
    """Project starting-grid entries to race, car number, driver and constructor."""
    if file_record(archive)["sha256"] != F1DB_SHA256:
        raise ValueError("Unexpected F1DB archive SHA-256")
    columns = {
        "year": "season",
        "round": "round_number",
        "driverNumber": "driver_number",
        "driverId": "driver_id",
        "constructorId": "constructor_id",
    }
    with ZipFile(archive) as source, source.open("f1db-races-starting-grid-positions.csv") as grid:
        rows = pd.read_csv(grid, usecols=list(columns), dtype={"driverNumber": "string"})
    races = pd.DataFrame(events)[["race_id", "season", "round_number"]]
    rows = rows.rename(columns=columns).merge(
        races, on=["season", "round_number"], validate="many_to_one"
    )
    rows["team_id"] = rows["constructor_id"].replace(TEAM_IDS)
    return rows[ROSTER_COLUMNS].sort_values(PAIR, ignore_index=True)


def validate_roster(roster, races):
    if list(roster) != ROSTER_COLUMNS or roster.isna().any().any():
        raise ValueError("Invalid roster columns or null identity")
    if set(roster.race_id) != set(races) or roster.duplicated(PAIR).any():
        raise ValueError("Roster must cover every race with unique race/car keys")
    if roster.duplicated(["race_id", "driver_id"]).any():
        raise ValueError("A driver cannot have multiple cars in the same race")
    if not roster.team_id.eq(roster.constructor_id.replace(TEAM_IDS)).all():
        raise ValueError("Unexpected team alias")


def rank_candidates(candidates):
    """Race coverage, then stop coverage, then row coverage, then stable IDs."""
    return sorted(
        candidates,
        key=lambda row: (*(-row[field] for field in RANK), row["driver_id"], row["team_id"]),
    )


def summarize_candidates(roster, audit, labelled):
    """Account for each observed training row once, with overlaps in D3 reason counts."""
    rows_by_pair = {
        (race["race_id"], row["driver_number"]): row
        for race in audit["races"]
        for row in race["drivers"]
    }
    pair_reasons, race_reasons = {}, {}
    for entry in audit["exclusions"]:
        race = entry["race_id"]
        key = (race, entry.get("driver_number"))
        reasons = (
            race_reasons.setdefault(race, [])
            if key[1] is None
            else pair_reasons.setdefault(key, [])
        )
        reasons.append(entry["reason_code"])

    evidence_by_pair = dict(tuple(labelled.groupby(PAIR, sort=False)))
    candidates = []
    for (driver, team), group in roster.groupby(IDENTITY, sort=True):
        roster_keys = list(group[PAIR].itertuples(index=False, name=None))
        observed = [key for key in roster_keys if key in rows_by_pair]
        kept = [key for key in observed if key[0] not in race_reasons and key not in pair_reasons]
        raw_rows = sum(rows_by_pair[key]["rows"] for key in observed)
        kept_rows = sum(rows_by_pair[key]["rows"] for key in kept)
        parts = [evidence_by_pair[key] for key in kept if key in evidence_by_pair]
        rows = pd.concat(parts) if parts else labelled.iloc[:0]
        usable = rows.loc[rows.y.notna()]
        seasons = {}
        for season, block in group.groupby(group.race_id.str[:4]):
            in_season = usable.loc[usable.race_id.str.startswith(season)]
            seasons[season] = {
                "grid_entries": len(block),
                "usable_races": in_season.race_id.nunique(),
                "usable_rows": len(in_season),
                "positive_stops": int(in_season.y.sum()),
            }
        candidates.append(
            {
                "driver_id": driver,
                "team_id": team,
                "grid_entries": len(group),
                "other_team_grid_entries": int(roster.driver_id.eq(driver).sum() - len(group)),
                "constructors": sorted(group.constructor_id.unique()),
                "raw_pairs": len(observed),
                "raw_rows": raw_rows,
                "omitted_d3_pairs": len(observed) - len(kept),
                "omitted_d3_rows": raw_rows - kept_rows,
                "race_exclusions": dict(
                    sorted(
                        Counter(
                            code for race, _ in observed for code in race_reasons.get(race, [])
                        ).items()
                    )
                ),
                "pair_exclusions_in_retained_races": dict(
                    sorted(
                        Counter(
                            code
                            for key in observed
                            if key[0] not in race_reasons
                            for code in pair_reasons.get(key, [])
                        ).items()
                    )
                ),
                "omitted_generated_rows_after_d3": kept_rows - len(rows),
                "label_omissions": rows.loc[rows.y.isna(), "reason_code"]
                .value_counts()
                .sort_index()
                .to_dict(),
                "usable_rows": len(usable),
                "usable_races": usable.race_id.nunique(),
                "positive_stops": int(usable.y.sum()),
                "missing_raw_on_usable_rows": usable[MISSING_FIELDS].isna().sum().to_dict(),
                "usable_inaccurate_rows": int((~usable.IsAccurate).sum()),
                "positive_rows_with_pit_marker_at_t": int(
                    (usable.y.eq(1) & (usable.PitInTime.notna() | usable.PitOutTime.notna())).sum()
                ),
                "seasons": seasons,
                "usable_race_ids": sorted(usable.race_id.unique()),
            }
        )
    return rank_candidates(candidates)


def cohort_audit(laps, events, counts, splits, roster):
    train_races = {race for race, split in splits["races"].items() if split == "train"}
    if set(laps.race_id) != train_races:
        raise ValueError("Cohort audit requires exactly the training races")
    train_roster = roster.loc[roster.race_id.isin(train_races)]
    raw = laps.rename(columns=dict(zip(RAW_KEY, KEY, strict=True)))
    seen = pd.MultiIndex.from_frame(raw[PAIR]).unique()
    if not seen.isin(pd.MultiIndex.from_frame(train_roster[PAIR])).all():
        raise ValueError("Unmapped training race/car keys")

    retained, audit = apply_exclusions(
        laps, [event for event in events if event["race_id"] in train_races], splits
    )
    labels, evidence = build_labels(retained)
    pairs = set(retained[["race_id", "DriverNumber"]].itertuples(index=False, name=None))
    field = laps.loc[laps.race_id.isin(retained.race_id.unique())]
    features = build_features(field, counts, pairs)
    if (
        not pd.MultiIndex.from_frame(labels[list(KEY)])
        .isin(pd.MultiIndex.from_frame(features[list(KEY)]))
        .all()
    ):
        raise ValueError("Accepted labels lack corresponding feature rows")
    observed = [*MISSING_FIELDS, "IsAccurate", "PitInTime", "PitOutTime"]
    evidence = evidence.merge(raw[[*KEY, *observed]], on=list(KEY), validate="one_to_one")
    candidates = summarize_candidates(train_roster, audit, evidence)
    if sum(row["usable_rows"] for row in candidates) != len(labels):
        raise ValueError("Candidate totals differ from the accepted label count")
    chosen = next(row for row in candidates if row["positive_stops"] > 0)

    focal = roster.loc[
        roster.driver_id.eq(chosen["driver_id"]) & roster.team_id.eq(chosen["team_id"])
    ]
    participation = {
        split: sorted(r for r in focal.race_id if splits["races"][r] == split)
        for split in ("val", "test")
    }
    checks = verify_context(field, counts, features, labels, focal)
    return {
        "ranking": [f"{field} descending" for field in RANK] + ["stable driver_id, team_id"],
        "train_races": len(train_races),
        "train_raw_rows": len(laps),
        "train_retained_races": retained.race_id.nunique(),
        "train_retained_real_feature_rows": len(features),
        "train_usable_rows": len(labels),
        "train_positive_stops": int(labels.y.sum()),
        "recommended": {name: chosen[name] for name in IDENTITY},
        "v1_held_out_grid_participation_only": participation,
        "context_checks": checks,
        "candidates": candidates,
    }


def verify_context(field, counts, features, labels, focal):
    """Check selected training rows against time-truncated full fields and a driver-only control."""
    keys = labels[list(KEY)].merge(focal[PAIR], on=PAIR, validate="many_to_one")
    expected = keys.merge(features, on=list(KEY), validate="one_to_one").set_index(list(KEY))
    focal_laps = field.merge(
        keys[PAIR].drop_duplicates().rename(columns={"driver_number": "DriverNumber"}),
        on=["race_id", "DriverNumber"],
        validate="many_to_one",
    )
    driver_only = build_features(focal_laps, counts).set_index(list(KEY)).loc[expected.index]
    field_columns = ["lap_time_rel", "gap_ahead", "gap_behind", "rival_pits_2"]
    changed = (~np.isclose(expected[field_columns], driver_only[field_columns], atol=1e-6)).sum(0)
    cutoff_rows = focal_laps.rename(columns=dict(zip(RAW_KEY, KEY, strict=True)))
    cutoffs = keys.merge(cutoff_rows[[*KEY, "Time"]], on=list(KEY), validate="one_to_one")
    cutoffs = cutoffs.sample(n=min(200, len(cutoffs)), random_state=42)
    races = dict(tuple(field.groupby("race_id")))
    by_race = {entry["race_id"]: entry for entry in counts}
    for race, driver, lap, cutoff in cutoffs.itertuples(index=False, name=None):
        raw = races[race]
        prefix = raw.loc[raw.Time.le(cutoff)].copy()
        prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
        count = by_race[race]
        count_prefix = {**count, "rows": [r for r in count["rows"] if r["Time"] <= cutoff]}
        actual = build_features(prefix, [count_prefix], {(race, driver)}).set_index(list(KEY))
        key = (race, driver, lap)
        np.testing.assert_allclose(actual.loc[key], expected.loc[key], rtol=0, atol=1e-6)
    return {
        "focal_training_cutoffs_checked": len(cutoffs),
        "seed": 42,
        "absolute_tolerance": 1e-6,
        "focal_usable_rows_changed_by_driver_only_input": dict(
            zip(field_columns, changed.tolist(), strict=True)
        ),
        "feature_columns_checked": list(FEATURES),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/raw/v1")
    parser.add_argument("--roster", type=Path, default=ROSTER)
    parser.add_argument("--f1db", type=Path, help="Verify the tracked roster against this archive")
    args = parser.parse_args()
    # Full snapshot integrity is checked separately by the existing verify-data CLI.
    raw = args.snapshot
    manifest_sha = file_record(raw / "manifest.json")["sha256"]
    if manifest_sha != file_record(ROOT / "manifests/data.json")["sha256"]:
        raise ValueError("Expected the accepted data-v1 manifest")
    manifest = read_json(raw / "manifest.json")
    payloads = {record["path"]: record for record in manifest["files"]}
    for name in ("laps.parquet", "events.json", "lap_count_evidence.json"):
        if file_record(raw / name) != payloads[name]:
            raise ValueError(f"Payload hash/size mismatch: {name}")
    events = read_json(raw / "events.json")
    splits = read_json(SPLITS)
    if build_split_manifest(events) != splits:
        raise ValueError("Split manifest differs from the accepted event schedule")
    roster = pd.read_csv(args.roster, dtype={"driver_number": "string"})
    validate_roster(roster, splits["races"])
    snapshot_keys = {
        (race["race_id"], row["driver_number"])
        for race in manifest["coverage"]["races"]
        for row in race["drivers"]
    }
    roster_keys = set(roster[PAIR].itertuples(index=False, name=None))
    if snapshot_keys - roster_keys:
        raise ValueError("Roster is missing race/car keys from the verified manifest")
    if args.f1db:
        pd.testing.assert_frame_equal(roster, build_roster(args.f1db, events))
    train = sorted(race for race, split in splits["races"].items() if split == "train")
    laps = pd.read_parquet(raw / "laps.parquet", filters=[("race_id", "in", train)])
    counts = [
        entry for entry in read_json(raw / "lap_count_evidence.json") if entry["race_id"] in train
    ]
    result = {
        "schema_version": 1,
        "inputs": {
            "data_manifest_sha256": manifest_sha,
            "splits_sha256": file_record(SPLITS)["sha256"],
            "roster_sha256": file_record(args.roster)["sha256"],
            "f1db_archive_sha256": F1DB_SHA256,
        },
        "roster_coverage": {
            "races": roster.race_id.nunique(),
            "grid_entries": len(roster),
            "matched_manifest_race_car_keys": len(snapshot_keys),
            "grid_only_race_car_keys": sorted(roster_keys - snapshot_keys),
        },
        **cohort_audit(laps, events, counts, splits, roster),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
