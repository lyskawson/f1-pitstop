import json

import numpy as np
import pandas as pd
import pytest

from pitstop.contracts import FEATURES
from pitstop.ingest import read_json, write_json
from pitstop.s2_data import (
    TEAMMATE,
    checked_bundle,
    correct_rule_events,
    digest,
    teammate_context,
    verify_hashes,
    write_bundle,
)
from pitstop.s2_metrics import alert_timing

RACE_A, RACE_B = "2025_01_R", "2025_02_R"


def test_teammate_cutoff_and_race_local_roster():
    laps = []
    for race in (RACE_A, RACE_B):
        for lap, time in enumerate((10, 20, 30, 40), start=1):
            laps.append((race, "1", lap, time, np.nan, False))
        laps.extend(
            [
                (race, "30", 1, 13, 11, False),
                (race, "30", 2, 20, 20, True),
                (race, "30", 3, 35, 30, False),
                (race, "30", 4, np.nan, 40, False),
                (race, "22", 1, 12, 12, False),
                (race, "22", 2, 20, 21, False),
                (race, "22", 3, 30, 30, False),
                (race, "22", 4, 40, 20, False),
                (race, "44", 1, 8, 8, False),
            ]
        )
    field = pd.DataFrame(
        laps,
        columns=["race_id", "DriverNumber", "LapNumber", "Time", "PitInTime", "FastF1Generated"],
    )
    roster = pd.DataFrame(
        [
            (RACE_A, "1", "red-bull"),
            (RACE_A, "30", "red-bull"),
            (RACE_A, "22", "racing-bulls"),
            (RACE_B, "1", "red-bull"),
            (RACE_B, "22", "red-bull"),
            (RACE_B, "30", "racing-bulls"),
            (RACE_B, "44", "ferrari"),
        ],
        columns=["race_id", "driver_number", "team_id"],
    )
    focal = roster.loc[roster.driver_number.eq("1")]
    result = teammate_context(field, roster, focal).set_index(["race_id", "lap_number"])
    np.testing.assert_array_equal(
        result.loc[RACE_A, list(TEAMMATE)], [[0, 0], [1, 1], [1, 1], [1, 1]]
    )
    np.testing.assert_array_equal(
        result.loc[RACE_B, list(TEAMMATE)], [[0, 0], [1, 1], [1, 1], [1, 1]]
    )

    # A generated in-lap and a real but incomplete in-lap cannot create a fresh pit signal.
    only_late = field.loc[~(field.DriverNumber.eq("30") & field.LapNumber.eq(1))]
    actual = teammate_context(only_late, roster, focal)
    assert actual.loc[actual.race_id.eq(RACE_A), TEAMMATE[0]].tolist() == [0, 0, 0, 1]
    assert actual.loc[actual.race_id.eq(RACE_A), TEAMMATE[1]].tolist() == [0, 0, 0, 1]

    # The lower boundary is open. An entry on the upper boundary is visible if its lap has finished.
    boundary = field.loc[~(field.DriverNumber.eq("22") & field.LapNumber.isin([2, 3]))]
    actual = teammate_context(boundary, roster, focal)
    assert actual.loc[actual.race_id.eq(RACE_B), TEAMMATE[0]].tolist() == [0, 1, 1, 0]
    upper = field.loc[~(field.DriverNumber.eq("22") & field.LapNumber.ne(3))]
    actual = teammate_context(upper, roster, focal)
    assert actual.loc[actual.race_id.eq(RACE_B), TEAMMATE[0]].tolist() == [0, 0, 1, 1]
    for race in (RACE_A, RACE_B):
        for lap, cutoff in enumerate((10, 20, 30, 40), start=1):
            prefix = field.loc[field.race_id.eq(race) & field.Time.le(cutoff)].copy()
            prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
            truncated = teammate_context(prefix, roster, focal.loc[focal.race_id.eq(race)])
            assert (
                truncated.iloc[-1][list(TEAMMATE)].tolist()
                == result.loc[race, lap][list(TEAMMATE)].tolist()
            )

    no_lookback = field.loc[~(field.DriverNumber.eq("1") & field.LapNumber.eq(1))]
    with pytest.raises(ValueError, match="Unresolved teammate cutoff"):
        teammate_context(no_lookback, roster, focal)


def test_qatar_sidecar_uses_event_identity():
    events = [
        {
            "season": 2023,
            "race_id": "2023_17_R",
            "event_name": "Qatar Grand Prix",
            "special_tyre_rule": False,
        },
        {
            "season": 2023,
            "race_id": "2023_18_R",
            "event_name": "United States Grand Prix",
            "special_tyre_rule": True,
        },
    ]
    sidecar = correct_rule_events(events, [(2023, "Qatar Grand Prix")])
    assert [row["special_tyre_rule"] for row in sidecar] == [True, False]
    assert [row["special_tyre_rule"] for row in events] == [False, True]


def test_episode_matching_is_chronological_one_to_one_with_gaps_and_race_resets():
    values = [
        (RACE_A, 1, 0, 0.9),
        (RACE_A, 2, 0, 0.9),
        (RACE_A, 3, 1, 0.1),
        (RACE_A, 4, 1, 0.9),
        (RACE_A, 6, 0, 0.9),
        (RACE_A, 7, 0, 0.1),
        (RACE_A, 8, 1, 0.1),
        (RACE_A, 9, 0, 0.9),
        (RACE_A, 12, 0, 0.9),
        (RACE_B, 1, 1, 0.9),
        (RACE_B, 2, 1, 0.9),
        ("2025_03_R", 1, 1, 0.1),
    ]
    rows = pd.DataFrame(values, columns=["race_id", "lap_number", "y", "score"]).assign(
        driver_number="1"
    )
    counts, records = alert_timing(rows.iloc[::-1], 0.9)
    first = records[RACE_A, "1"]
    assert first["emission_laps"] == [1, 4, 6, 9, 12]
    assert [(m["stop_lap"], m["forecast_lap"]) for m in first["matches"]] == [
        (4, 2),
        (5, 5),
        (9, 7),
    ]
    assert first["unmatched_forecast_laps"] == [10, 13]
    assert records[RACE_B, "1"]["missed_stop_laps"] == [3]
    assert records["2025_03_R", "1"]["alerts"] == 0
    assert counts["early"] == 2 and counts["on_time"] == 2 and counts["late"] == 0
    assert counts["timely"] == 2 and counts["missed"] == 2 and counts["false_alarms"] == 2
    assert counts["mean_signed_error_laps"] == -1
    assert counts["mean_absolute_error_laps"] == 1


def test_episode_keeps_late_forecast_and_does_not_match_outside_window():
    rows = pd.DataFrame(
        {
            "race_id": RACE_A,
            "driver_number": "1",
            "lap_number": [1, 2, 5, 7],
            "y": [1, 0, 1, 0],
            "score": [0.1, 0.8, 0.1, 0.8],
        }
    )
    counts, _ = alert_timing(rows, 0.5)
    assert counts["offset_counts"] == {"-2": 0, "-1": 0, "0": 0, "1": 1}
    assert counts["false_alarms"] == counts["missed"] == 1


@pytest.fixture
def bundles(tmp_path):
    source = pd.DataFrame(
        {
            "race_id": ["2023_01_R"] * 3 + ["2024_01_R", RACE_A],
            "driver_number": ["1", "1", "44", "1", "1"],
            "lap_number": [1, 2, 1, 1, 1],
            "block": ["fit"] * 3 + ["selection", "historical"],
            "y": np.array([0, 1, 1, 0, 1], dtype="int8"),
            "focal": [True, True, False, True, True],
            "special_tyre_rule": False,
        }
    )
    for feature in FEATURES:
        source[feature] = [1.0, 2.0, 30.0, 300.0, 400.0]
    source[["sc", "vsc"]] = False
    source[list(TEAMMATE)] = 0.0
    source.to_parquet(tmp_path / "unscaled.parquet", index=False)
    for name in ("focal15", "reference15", "focal17"):
        write_bundle(tmp_path, source, name)
    freeze = {
        "race_blocks": {
            "fit": ["2023_01_R"],
            "selection": ["2024_01_R"],
            "historical": [RACE_A],
            "locked": ["2025_13_R"],
        },
        "payloads": {
            str(p.relative_to(tmp_path)): digest(p) for p in tmp_path.rglob("*") if p.is_file()
        },
    }
    return tmp_path, freeze


def test_scaler_fit_sets_and_alignment(bundles):
    root, freeze = bundles
    reference, reference_x = checked_bundle(root, freeze, "reference15")
    focal, focal_x = checked_bundle(root, freeze, "focal15")
    expanded, expanded_x = checked_bundle(root, freeze, "focal17")
    assert len(reference) == len(focal) + 1
    assert focal.equals(expanded)
    np.testing.assert_array_equal(focal_x, expanded_x[:, :15])
    np.testing.assert_array_equal(expanded_x[:, 15:], 0)
    np.testing.assert_allclose(reference_x[:3, 0].mean(), 0, atol=1e-6)
    np.testing.assert_allclose(focal_x[:2, 0], [-1, 1])
    assert focal_x[2, 0] > 100


def test_s1_unchanged_row_id_mutation_passes_v1_predict_but_s2_rejects(tmp_path, bundles):
    from test_train import make_config

    from pitstop.predict import predict_run
    from pitstop.train import train

    root = tmp_path / "v1"
    root.mkdir()
    config = make_config(root, "logreg")
    array = root / "data/tabular.npz"
    preprocess = root / "data/preprocess.json"
    frozen = read_json(preprocess)
    frozen["payload_sha256"] = {array.name: digest(array)}
    write_json(preprocess, frozen)
    run = root / "runs" / train(config)["run_id"]
    before = pd.read_parquet(run / "predictions.parquet")
    _mutate_array(array, slice(100, 200))
    predict_run(run)
    after = pd.read_parquet(run / "predictions.parquet")
    assert before.drop(columns="score").equals(after.drop(columns="score"))
    assert before.score.ne(after.score).groupby(after.split).sum().to_dict() == {
        "train": 0,
        "val": 100,
    }
    assert json.loads((run / "preprocess.json").read_text()) == frozen

    v2, freeze = bundles
    _mutate_array(v2 / "focal15/tabular.npz", slice(2, 3))
    with pytest.raises(ValueError, match="Frozen SHA-256 mismatch.*tabular.npz"):
        checked_bundle(v2, freeze, "focal15")


def _mutate_array(path, chosen):
    with np.load(path, allow_pickle=False) as arrays:
        row_ids, changed = arrays["row_id"], arrays["X"].copy()
    changed[chosen, 0] += 5
    np.savez_compressed(path, row_id=row_ids, X=changed)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("preprocess.json", "Scaler differs"),
        ("samples.parquet", "keys, race blocks or labels differ"),
        ("tabular.npz", "row alignment or scaled inputs differ"),
    ],
)
def test_inconsistent_bundle_rejected_even_with_updated_payload_hash(bundles, name, message):
    root, freeze = bundles
    relative = f"focal15/{name}"
    path = root / relative
    if name == "preprocess.json":
        wrong_fit = read_json(root / "reference15/preprocess.json")
        wrong_fit.update(feature_order=list(FEATURES))
        write_json(path, wrong_fit)
    elif name == "samples.parquet":
        sample = pd.read_parquet(path)
        sample.loc[2, "y"] = 1
        sample.to_parquet(path, index=False)
    else:
        _mutate_array(path, slice(2, 3))
    freeze["payloads"][relative] = digest(path)
    with pytest.raises(ValueError, match=message):
        checked_bundle(root, freeze, "focal15")


def test_locked_race_is_rejected_even_with_fresh_payload_hashes(bundles):
    root, freeze = bundles
    source = pd.read_parquet(root / "unscaled.parquet")
    source.loc[source.block.eq("historical"), "race_id"] = "2025_13_R"
    source.to_parquet(root / "unscaled.parquet", index=False)
    archive = root / "focal15/samples.parquet"
    samples = pd.read_parquet(archive)
    samples.loc[samples.block.eq("historical"), "race_id"] = "2025_13_R"
    samples.to_parquet(archive, index=False)
    for file in ("unscaled.parquet", "focal15/samples.parquet"):
        freeze["payloads"][file] = digest(root / file)
    with pytest.raises(ValueError, match="frozen race blocks"):
        checked_bundle(root, freeze, "focal15")


def test_wrong_raw_manifest_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"snapshot": "v1"})
    expected = {"manifest.json": digest(manifest)}
    write_json(manifest, {"snapshot": "different"})
    with pytest.raises(ValueError, match="Frozen SHA-256 mismatch.*manifest.json"):
        verify_hashes(tmp_path, expected)
