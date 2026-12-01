"""Isolated S2 race selection, teammate features and frozen tabular bundles."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pitstop.contracts import FEATURES, KEY, RAW_KEY
from pitstop.dataset import apply_scaling, fit_scaling
from pitstop.features import build_features
from pitstop.ingest import ROOT, file_record, read_json, verify_data, write_json
from pitstop.labels import build_labels
from pitstop.splits import apply_exclusions

PAIR = list(KEY[:2])
TEAMMATE = ("teammate_pit_2", "teammate_history_available")
BUNDLES = {
    "reference15": FEATURES,
    "focal15": FEATURES,
    "focal17": (*FEATURES, *TEAMMATE),
}
BLOCKS = ("fit", "selection", "historical", "locked")
METADATA = [*KEY, "block", "y", "sc", "vsc", "special_tyre_rule"]


def digest(path):
    return file_record(path)["sha256"]


def verify_hashes(root, expected):
    for name, sha256 in expected.items():
        path = root / name
        if not path.is_file() or digest(path) != sha256:
            raise ValueError(f"Frozen SHA-256 mismatch: {path}")


def race_blocks(events, config):
    """Assign every race once, checking the complete historical and locked round ranges."""
    blocks = dict.fromkeys(BLOCKS)
    blocks["fit"] = sorted(e["race_id"] for e in events if e["season"] in config["fit_seasons"])
    blocks["selection"] = sorted(
        e["race_id"] for e in events if e["season"] == config["selection_season"]
    )
    for block in ("historical", "locked"):
        first, last = config[f"{block}_rounds"]
        season = config["historical_season"]
        blocks[block] = [f"{season}_{number:02d}_R" for number in range(first, last + 1)]
    assigned = [race for races in blocks.values() for race in races]
    raw_ids = [event["race_id"] for event in events]
    if len(assigned) != len(raw_ids) or len(assigned) != len(set(assigned)):
        raise ValueError("S2 race blocks overlap or have incomplete coverage")
    if (
        set(assigned) != set(raw_ids)
        or blocks["historical"] != [f"2025_{number:02d}_R" for number in range(1, 13)]
        or blocks["locked"] != [f"2025_{number:02d}_R" for number in range(13, 25)]
    ):
        raise ValueError("S2 requires the fixed 2025 historical and locked blocks")
    return blocks


def correct_rule_events(events, identities):
    """Produce a v2 sidecar from verified event names, preserving the raw events."""
    rules = {tuple(identity) for identity in identities}
    found = [
        (e["season"], e["event_name"]) for e in events if (e["season"], e["event_name"]) in rules
    ]
    if sorted(found) != sorted(rules):
        raise ValueError("Special rule identities must each resolve to exactly one event")
    return [
        dict(event, special_tyre_rule=(event["season"], event["event_name"]) in rules)
        for event in events
    ]


def teammate_context(laps, roster, focal):
    """Build the two binary inputs from completed real laps of the race-local teammate."""
    real = laps.loc[~laps.FastF1Generated]
    in_race = dict(tuple(real.groupby("race_id")))
    rows = []
    for race, driver, team in focal[[*PAIR, "team_id"]].itertuples(index=False, name=None):
        field = in_race[race]
        teammate_cars = roster.loc[
            roster.race_id.eq(race) & roster.team_id.eq(team) & roster.driver_number.ne(driver),
            "driver_number",
        ]
        teammates = field.loc[field.DriverNumber.isin(teammate_cars) & np.isfinite(field.Time)]
        own = field.loc[field.DriverNumber.eq(driver)]
        by_lap = own.set_index("LapNumber").Time
        for lap, cutoff in own[["LapNumber", "Time"]].itertuples(index=False, name=None):
            low = by_lap.get(lap - 2, np.nan) if lap > 2 else -np.inf
            if (lap > 2 and not np.isfinite(low)) or not np.isfinite(cutoff):
                raise ValueError(f"Unresolved teammate cutoff: {race}, car {driver}, lap {lap}")
            seen = teammates.loc[teammates.Time.le(cutoff)]
            pit = (seen.PitInTime.gt(low) & seen.PitInTime.le(cutoff)).any()
            rows.append((race, driver, lap, float(pit), float(not seen.empty)))
    return pd.DataFrame(rows, columns=[*KEY, *TEAMMATE])


def _cutoff_audit(field, counts, source, roster, focal, seed):
    training = source.loc[source.block.eq("fit") & source.focal]
    samples = training.sample(n=min(200, len(training)), random_state=seed)
    by_race = dict(tuple(field.groupby("race_id")))
    evidence = {entry["race_id"]: entry for entry in counts}
    for _, sample in samples.iterrows():
        race, driver, lap = (sample[column] for column in KEY)
        current = by_race[race]
        cutoff = current.loc[
            current.DriverNumber.eq(driver) & current.LapNumber.eq(lap), "Time"
        ].item()
        prefix = current.loc[current.Time.le(cutoff)].copy()
        prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
        count = evidence[race]
        count_prefix = dict(count, rows=[row for row in count["rows"] if row["Time"] <= cutoff])
        features = build_features(prefix, [count_prefix], {(race, driver)})
        team = teammate_context(prefix, roster, focal.loc[focal.race_id.eq(race)])
        row = features.merge(team, on=list(KEY), validate="one_to_one").set_index(list(KEY))
        cols = list(BUNDLES["focal17"])
        np.testing.assert_allclose(
            row.loc[(race, driver, lap), cols].to_numpy(float),
            sample[cols].to_numpy(float),
            rtol=0,
            atol=1e-6,
        )
    return {
        "checked": len(samples),
        "seed": seed,
        "atol": 1e-6,
        "feature_order": list(BUNDLES["focal17"]),
    }


def _coverage(focal, field, evidence, audit, race_to_block):
    result = {}
    for race, driver in focal[PAIR].itertuples(index=False, name=None):
        raw = field.loc[field.race_id.eq(race) & field.DriverNumber.eq(driver)]
        labels = evidence.loc[evidence.race_id.eq(race) & evidence.driver_number.eq(driver)]
        excluded = [
            entry["reason_code"]
            for entry in audit["exclusions"]
            if entry["race_id"] == race and entry.get("driver_number", driver) == driver
        ]
        result[race] = {
            "block": race_to_block[race],
            "driver_number": driver,
            "exclusions": excluded,
            "raw_rows": len(raw),
            "generated_laps": sorted(raw.loc[raw.FastF1Generated, "LapNumber"].tolist()),
            "missing_raw_lap_keys_through_last_observed": sorted(
                set(range(1, int(raw.LapNumber.max()) + 1)) - set(raw.LapNumber)
                if len(raw)
                else set()
            ),
            "scored_rows": int(labels.y.notna().sum()),
            "positive_stops": int(labels.y.eq(1).sum()),
            "omitted_by_reason": labels.loc[labels.y.isna(), "reason_code"]
            .value_counts()
            .to_dict(),
            "omitted_laps": sorted(labels.loc[labels.y.isna(), "lap_number"].tolist()),
        }
    return result


def make_source(config, output):
    paths = {name: ROOT / path for name, path in config["paths"].items()}
    raw = paths["raw"]
    manifest = raw / "manifest.json"
    verify_hashes(raw, {manifest.name: digest(paths["accepted_manifest"])})
    verify_data(manifest)
    events = read_json(raw / "events.json")
    blocks = race_blocks(events, config["blocks"])
    corrected = correct_rule_events(events, config["rule_events"])
    race_to_block = {race: block for block in BLOCKS[:3] for race in blocks[block]}
    selected = sorted(race_to_block)
    ordered_events = [e for e in corrected if e["race_id"] in selected]
    field = pd.read_parquet(raw / "laps.parquet", filters=[("race_id", "in", selected)])
    counts = [e for e in read_json(raw / "lap_count_evidence.json") if e["race_id"] in selected]
    roster = pd.read_csv(paths["roster"], dtype=str)
    observed = field.rename(columns=dict(zip(RAW_KEY, KEY, strict=True)))
    if (
        roster.duplicated(PAIR).any()
        or roster.duplicated(["race_id", "driver_id"]).any()
        or roster.isna().any().any()
        or not pd.MultiIndex.from_frame(observed[PAIR])
        .isin(pd.MultiIndex.from_frame(roster[PAIR]))
        .all()
    ):
        raise ValueError("Raw race/car keys require unique, complete roster identities")
    retained, audit = apply_exclusions(field, ordered_events, read_json(paths["v1_splits"]))
    labels, evidence = build_labels(retained)
    focal = roster.loc[roster.race_id.isin(selected)]
    for column, identity in config["cohort"].items():
        focal = focal.loc[focal[column].eq(identity)]
    if not focal.race_id.is_unique or set(focal.race_id) != set(selected):
        raise ValueError("Expected one focal driver/team entry per assigned race")

    pairs = retained.rename(columns={"DriverNumber": "driver_number"})[PAIR].drop_duplicates()
    eligible_focal = focal.merge(pairs, on=PAIR, validate="one_to_one")
    fit_pairs = pairs.loc[pairs.race_id.isin(blocks["fit"])]
    target_pairs = pd.concat([fit_pairs, eligible_focal[PAIR]]).drop_duplicates()
    context = field.loc[field.race_id.isin(target_pairs.race_id)]
    features = build_features(context, counts, set(target_pairs.itertuples(index=False, name=None)))
    team = teammate_context(context, roster, eligible_focal)
    source = labels.merge(target_pairs, on=PAIR, validate="many_to_one")
    source = source.merge(features, on=list(KEY), how="left", validate="one_to_one")
    source = source.merge(team, on=list(KEY), how="left", validate="one_to_one")
    source["focal"] = pd.MultiIndex.from_frame(source[PAIR]).isin(
        pd.MultiIndex.from_frame(focal[PAIR])
    )
    source["block"] = source.race_id.map(race_to_block)
    source["special_tyre_rule"] = source.race_id.map(
        {e["race_id"]: e["special_tyre_rule"] for e in ordered_events}
    )
    if (
        source[list(FEATURES)].isna().any().any()
        or source.loc[source.focal, list(TEAMMATE)].isna().any().any()
    ):
        raise ValueError("An admitted label is missing required causal features")
    source[["sc", "vsc"]] = source[["sc", "vsc"]].astype(bool)
    source = source.sort_values(list(KEY), ignore_index=True)
    source.to_parquet(output / "unscaled.parquet", index=False)
    write_json(output / "events-v2.json", corrected)
    write_json(output / "coverage.json", _coverage(focal, field, evidence, audit, race_to_block))
    check = _cutoff_audit(context, counts, source, roster, eligible_focal, config["seed"])
    return blocks, check


def bundle_from_source(source, name):
    """Build exact bundle rows, scaled data and independently recomputable scaler provenance."""
    columns = list(BUNDLES[name])
    rows = source if name == "reference15" else source.loc[source.focal]
    samples = rows[METADATA].reset_index(drop=True)
    samples.insert(0, "row_id", np.arange(len(samples), dtype="int64"))
    fit = samples.block.eq("fit")
    scaling = fit_scaling(rows.loc[rows.block.eq("fit")])
    matrix = apply_scaling(rows[columns], scaling).to_numpy("float32")
    fit_row_hash = hashlib.sha256(samples.loc[fit, "row_id"].to_numpy("<i8").tobytes()).hexdigest()
    fit_key_hash = hashlib.sha256(
        samples.loc[fit, [*KEY, "y"]].to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    preprocess = {
        "feature_order": columns,
        "fit_block": "fit",
        "fit_rows": int(fit.sum()),
        "fit_row_ids_sha256": fit_row_hash,
        "fit_keys_and_labels_sha256": fit_key_hash,
        "scaling": scaling,
    }
    return samples, matrix, preprocess


def write_bundle(output, source, name):
    folder = output / name
    folder.mkdir()
    samples, matrix, preprocess = bundle_from_source(source, name)
    samples.to_parquet(folder / "samples.parquet", index=False)
    np.savez_compressed(folder / "tabular.npz", row_id=samples.row_id.to_numpy(), X=matrix)
    write_json(folder / "preprocess.json", preprocess)


def checked_bundle(root, freeze, name):
    """Verify producer bytes, labels, fit set, feature order, row IDs and scaled inputs."""
    root = Path(root)
    files = (
        "unscaled.parquet",
        *(f"{name}/{file}" for file in ("samples.parquet", "tabular.npz", "preprocess.json")),
    )
    verify_hashes(root, {file: freeze["payloads"][file] for file in files})
    source = pd.read_parquet(root / files[0])
    expected, expected_x, expected_scaler = bundle_from_source(source, name)
    samples = pd.read_parquet(root / files[1])
    if not samples.equals(expected):
        raise ValueError(f"Frozen keys, race blocks or labels differ for {name}")
    if read_json(root / files[3]) != expected_scaler:
        raise ValueError(f"Scaler differs from the declared training rows for {name}")
    with np.load(root / files[2], allow_pickle=False) as arrays:
        row_ids, matrix = arrays["row_id"], arrays["X"]
    if (
        row_ids.dtype != np.int64
        or not np.array_equal(row_ids, samples.row_id)
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, expected_x)
    ):
        raise ValueError(f"Frozen row alignment or scaled inputs differ for {name}")
    observed_blocks = samples.race_id.map(
        {race: block for block in BLOCKS[:3] for race in freeze["race_blocks"][block]}
    )
    if not observed_blocks.equals(samples.block) or not set(samples.block) == set(BLOCKS[:3]):
        raise ValueError("S2 samples violate the frozen race blocks")
    return samples, matrix
