import numpy as np
import pandas as pd
import pytest
import yaml

from pitstop import s3
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT, write_json
from pitstop.s2_data import digest
from pitstop.s3 import comparison
from pitstop.s3_data import (
    BUNDLES,
    HISTORY,
    TRAFFIC,
    bundle_from_base,
    checked_bundle,
    pit_visits,
    stop_history,
    traffic_context,
    write_bundle,
)

RACE_A, RACE_B = "2023_01_R", "2023_02_R"
NAN = np.nan
COLUMNS = [
    "race_id",
    "DriverNumber",
    "LapNumber",
    "Time",
    "PitInTime",
    "PitOutTime",
    "Stint",
    "Compound",
    "TyreLife",
    "Position",
    "FastF1Generated",
]


def _prefix(laps, cutoff):
    prefix = laps.loc[laps.Time.le(cutoff)].copy()
    prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
    return prefix


def _history_laps():
    rows = [
        # Car 1: a compound change, a penalty transit, then a change with a generated out-lap.
        (RACE_A, "1", 1, 100, NAN, NAN, 1, "MEDIUM", 1, 1, False),
        (RACE_A, "1", 2, 200, 195, NAN, 1, "MEDIUM", 2, 1, False),
        (RACE_A, "1", 3, 300, NAN, 215, 2, "HARD", 1, 1, False),
        (RACE_A, "1", 4, 400, 395, NAN, 2, "HARD", 2, 1, False),
        (RACE_A, "1", 5, 500, NAN, 410, 3, "HARD", 3, 1, False),
        (RACE_A, "1", 6, 600, 595, NAN, 3, "HARD", 4, 1, False),
        (RACE_A, "1", 7, 700, NAN, 610, 4, "SOFT", 1, 1, True),
        (RACE_A, "1", 8, 800, NAN, NAN, 4, "SOFT", 2, 1, False),
        # Car 2: a same-compound age discontinuity, a missing exit lap and unknown tyre evidence.
        (RACE_A, "2", 1, 110, NAN, NAN, 1, "MEDIUM", 9, 2, False),
        (RACE_A, "2", 2, 210, 205, NAN, 1, "MEDIUM", 10, 2, False),
        (RACE_A, "2", 3, 310, NAN, 225, 2, "MEDIUM", 1, 2, False),
        (RACE_A, "2", 4, 410, 405, NAN, 2, "MEDIUM", 2, 2, False),
        (RACE_A, "2", 6, 610, 605, NAN, 3, "MEDIUM", 1, 2, False),
        (RACE_A, "2", 7, 710, NAN, 625, 4, None, NAN, 2, False),
        # Car 3: tyre evidence supports a change, but the out-lap never has a session time.
        (RACE_A, "3", 1, 120, NAN, NAN, 1, "SOFT", 1, 3, False),
        (RACE_A, "3", 2, 220, 215, NAN, 1, "SOFT", 2, 3, False),
        (RACE_A, "3", 3, NAN, NAN, 235, 2, "HARD", 1, 3, False),
        # Car 1 in the next race starts again from zero.
        (RACE_B, "1", 1, 100, NAN, NAN, 1, "HARD", 1, 1, False),
        (RACE_B, "1", 2, 200, NAN, NAN, 1, "HARD", 2, 1, False),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def test_pit_visits_keep_unresolved_visits_separate():
    visits = pit_visits(_history_laps()).set_index(["driver_number", "in_lap"])
    assert visits.loc[("1", 2), "reason_code"] == "compound_change"
    assert visits.loc[("1", 2), "confirmed_at"] == 300
    assert visits.loc[("1", 4), "reason_code"] == "unconfirmed_continuous_tyres"
    assert visits.loc[("1", 6), "reason_code"] == "missing_exit_lap"
    assert visits.loc[("2", 2), "reason_code"] == "same_compound_age_discontinuity"
    assert visits.loc[("2", 4), "reason_code"] == "missing_exit_lap"
    assert visits.loc[("2", 6), "reason_code"] == "missing_or_unknown_tyre_evidence"
    assert visits.loc[("3", 2), "reason_code"] == "compound_change"
    assert visits.confirmed.tolist() == [True, False, False, True, False, False, False]
    assert visits.confirmed_at.isna().tolist() == [not c for c in visits.confirmed]


def test_stop_history_waits_for_confirmed_out_lap_and_resets_by_race():
    laps = _history_laps()
    focal = pd.DataFrame({"race_id": [RACE_A, RACE_B], "driver_number": ["1", "1"]})
    history = stop_history(laps, focal).set_index(["race_id", "lap_number"])
    # Lap 7 is generated, so no row. The Stint advance at lap 5 is a penalty transit.
    assert history.loc[RACE_A, list(HISTORY)].values.tolist() == [
        [0, 0],
        [0, 0],
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4],
        [1, 6],
    ]
    stint = laps.loc[laps.race_id.eq(RACE_A) & laps.DriverNumber.eq("1")].set_index("LapNumber")
    assert stint.Stint[5] - 1 == 2 and history.loc[(RACE_A, 5), "confirmed_changes"] == 1
    assert history.loc[RACE_B, list(HISTORY)].values.tolist() == [[0, 0], [0, 0]]

    for race in (RACE_A, RACE_B):
        local = focal.loc[focal.race_id.eq(race)]
        for lap in history.loc[race].index:
            cutoff = laps.loc[
                laps.race_id.eq(race) & laps.DriverNumber.eq("1") & laps.LapNumber.eq(lap), "Time"
            ].item()
            truncated = stop_history(_prefix(laps.loc[laps.race_id.eq(race)], cutoff), local)
            assert truncated.iloc[-1][list(HISTORY)].tolist() == (
                history.loc[(race, lap), list(HISTORY)].tolist()
            )

    missing_time = laps.loc[~(laps.DriverNumber.eq("1") & laps.LapNumber.eq(3))].copy()
    missing_time.loc[missing_time.DriverNumber.eq("1") & missing_time.LapNumber.eq(4), "Time"] = NAN
    with pytest.raises(ValueError, match="Unresolved S3 cutoff"):
        stop_history(missing_time, focal)


def _traffic_laps(teammate_position):
    rows = []
    focal = [(100, 3), (200, 4), (300, 3), (400, 5), (500, NAN), (600, 4)]
    for lap, (time, place) in enumerate(focal, start=1):
        rows.append(("1", lap, time, NAN, place, False))
    rows += [
        # Nearby rival: its in-lap finishes after lap 3's cutoff and leaves the window at lap 5.
        ("16", 1, 105, NAN, 4, False),
        ("16", 2, 205, NAN, 4, False),
        ("16", 3, 310, 290, 5, False),
        # Race-local teammate in a nearby position.
        ("11", 1, 110, NAN, teammate_position, False),
        ("11", 2, 210, NAN, teammate_position, False),
        ("11", 3, 305, 280, teammate_position, False),
        # Three places away.
        ("44", 1, 102, NAN, 7, False),
        ("44", 2, 202, NAN, 7, False),
        ("44", 3, 302, 295, 7, False),
        # A lapped car two places behind in running order, entering twice.
        ("4", 1, 150, NAN, 5, False),
        ("4", 2, 290, NAN, 5, False),
        ("4", 3, 395, 340, 5, False),
        ("4", 4, 399, 397, 5, False),
        # Generated in-lap.
        ("55", 1, 115, NAN, 3, False),
        ("55", 2, 215, NAN, 3, False),
        ("55", 3, 390, 350, 3, True),
        # Rival position unavailable at entry.
        ("63", 1, 120, NAN, 6, False),
        ("63", 2, 220, NAN, NAN, False),
        ("63", 3, 330, 320, 6, False),
        # Entry inside the window, but the in-lap finishes after every cutoff.
        ("22", 1, 130, NAN, 2, False),
        ("22", 2, 610, 450, 2, False),
    ]
    rows += [("81", lap, 1 + 100 * lap, NAN, 3, False) for lap in range(1, 6)]
    rows.append(("81", 6, 595, 590, 3, False))  # focal position unavailable at this entry
    return pd.DataFrame(
        rows,
        columns=["DriverNumber", "LapNumber", "Time", "PitInTime", "Position", "FastF1Generated"],
    )


def test_traffic_context_window_teammates_positions_and_resets():
    laps = pd.concat(
        [
            _traffic_laps(teammate_position=3).assign(race_id=RACE_A),
            _traffic_laps(teammate_position=1).assign(race_id=RACE_B),
        ],
        ignore_index=True,
    )
    roster = pd.DataFrame(
        [
            (RACE_A, "1", "red-bull"),
            (RACE_A, "11", "red-bull"),
            (RACE_A, "16", "ferrari"),
            (RACE_B, "1", "red-bull"),
            (RACE_B, "16", "red-bull"),
            (RACE_B, "11", "alpine"),
        ],
        columns=["race_id", "driver_number", "team_id"],
    )
    focal = roster.loc[roster.driver_number.eq("1")]
    result = traffic_context(laps, roster, focal).set_index(["race_id", "lap_number"])
    columns = [*TRAFFIC, "gain_observed", "nearby_candidates", "nearby_unavailable"]
    assert result.loc[RACE_A, columns].values.tolist() == [
        [0, 0, False, 0, 0],
        [-1, 0, True, 0, 0],
        [1, 0, True, 0, 0],
        [-2, 2, True, 5, 1],
        [0, 1, False, 3, 1],
        [0, 0, False, 1, 1],
    ]
    # Race B swaps the teammate. Car 11 is now a rival but three places ahead.
    assert result.loc[(RACE_B, 4), columns].tolist() == [-2, 1, True, 5, 1]

    for race in (RACE_A, RACE_B):
        local = focal.loc[focal.race_id.eq(race)]
        for lap in range(1, 7):
            cutoff = 100.0 * lap
            truncated = traffic_context(
                _prefix(laps.loc[laps.race_id.eq(race)], cutoff), roster, local
            )
            assert truncated.iloc[-1][columns].tolist() == result.loc[(race, lap), columns].tolist()

    no_lookback = laps.loc[~(laps.DriverNumber.eq("1") & laps.LapNumber.eq(2))]
    with pytest.raises(ValueError, match="Unresolved S3 window"):
        traffic_context(no_lookback, roster, focal)


def _base(n_per_block=4):
    rows = []
    for block, season in (("fit", "2022"), ("selection", "2024"), ("historical", "2025")):
        for lap in range(1, n_per_block + 1):
            rows.append((f"{season}_01_R", "1", lap, block, int(lap == 2), False, False, False))
    samples = pd.DataFrame(
        rows,
        columns=[*KEY, "block", "y", "sc", "vsc", "special_tyre_rule"],
    ).astype({"y": "int8"})
    samples.insert(0, "row_id", np.arange(len(samples), dtype="int64"))
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(len(samples), len(FEATURES))).astype("float32")
    features = samples[list(KEY)].assign(
        confirmed_changes=np.arange(len(samples), dtype=float) % 3,
        laps_since_change=np.arange(len(samples), dtype=float),
        position_gain=0.0,
        nearby_rival_pits_2=np.arange(len(samples), dtype=float) % 2,
    )
    return samples, matrix, features


def test_bundles_keep_s2_rows_fit_scaling_on_fit_keys_and_reject_mutations(tmp_path):
    samples, matrix, features = _base()
    rows, x, preprocess = bundle_from_base(samples, matrix, features, "history17")
    assert set(rows.block) == {"fit", "selection"}
    assert rows.row_id.tolist() == list(range(8))
    np.testing.assert_array_equal(x[:, : len(FEATURES)], matrix[:8])
    np.testing.assert_allclose(x[rows.block.eq("fit"), len(FEATURES) :].mean(axis=0), 0, atol=1e-6)
    assert preprocess["feature_order"] == list(BUNDLES["history17"])
    assert preprocess["fit_rows"] == 4
    _, traffic_x, traffic = bundle_from_base(samples, matrix, features, "traffic17")
    assert traffic["scaling"]["scale"][0] == 1.0  # a constant column keeps unit scale
    assert np.isfinite(traffic_x).all()

    features.to_parquet(tmp_path / "features.parquet", index=False)
    write_bundle(tmp_path, samples, matrix, features, "history17")
    files = ["features.parquet", *(f"history17/{f}" for f in ("samples.parquet", "tabular.npz"))]
    files.append("history17/preprocess.json")
    payloads = {file: digest(tmp_path / file) for file in files}
    checked_bundle(tmp_path, payloads, samples, matrix, "history17")

    # Same row IDs and shape with changed values cannot pass, even with refreshed hashes.
    np.savez_compressed(tmp_path / "history17/tabular.npz", row_id=rows.row_id.to_numpy(), X=x + 1)
    payloads["history17/tabular.npz"] = digest(tmp_path / "history17/tabular.npz")
    with pytest.raises(ValueError, match="row alignment"):
        checked_bundle(tmp_path, payloads, samples, matrix, "history17")
    np.savez_compressed(tmp_path / "history17/tabular.npz", row_id=rows.row_id.to_numpy(), X=x)
    payloads["history17/tabular.npz"] = digest(tmp_path / "history17/tabular.npz")

    write_json(tmp_path / "history17/preprocess.json", preprocess | {"fit_rows": 3})
    payloads["history17/preprocess.json"] = digest(tmp_path / "history17/preprocess.json")
    with pytest.raises(ValueError, match="scaler"):
        checked_bundle(tmp_path, payloads, samples, matrix, "history17")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_bundle(
            tmp_path, payloads | {"features.parquet": "0" * 64}, samples, matrix, "history17"
        )

    missing = features.iloc[1:]
    with pytest.raises(ValueError, match="missing"):
        bundle_from_base(samples, matrix, missing, "history17")


def test_comparison_requires_identical_keys_and_pairs_each_variant():
    samples, _, _ = _base(n_per_block=6)
    rows = samples.loc[samples.block.eq("selection")].drop(columns=["row_id", "block"])
    rows = rows.assign(split="selection", target_lap=rows.lap_number + 1)
    predictions = {
        "focal_logreg": rows.assign(score=0.1),
        "history_logreg": rows.assign(score=np.where(rows.y.eq(1), 0.9, 0.1)),
    }
    thresholds = {"focal_logreg": 0.5, "history_logreg": 0.5}
    bootstrap = {"samples": 10, "seed": 42}
    result = comparison(predictions, thresholds, {"history_logreg": "focal_logreg"}, bootstrap)
    assert list(result["paired"]) == ["history_logreg minus focal_logreg"]
    assert result["models"]["history_logreg"]["alert_timing"]["timely"] == 1
    assert result["leakage_audit"]["required"]  # perfect separation must trigger the D8 audit

    shifted = predictions | {"history_logreg": predictions["history_logreg"].assign(y=0)}
    with pytest.raises(ValueError, match="identical focal keys"):
        comparison(shifted, thresholds, {"history_logreg": "focal_logreg"}, bootstrap)


def test_s2_record_comes_from_the_config_and_mismatches_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "ROOT", tmp_path)
    s2_config = {"paths": {"processed": "processed", "runs": "runs"}}
    for folder in ("processed", "runs/frozen", "record"):
        (tmp_path / folder).mkdir(parents=True)
    write_json(tmp_path / "processed/inputs.json", {"producer_commit": "a"})
    write_json(tmp_path / "runs/frozen/models.json", {"payloads": {}})
    write_json(tmp_path / "record/inputs.json", {"producer_commit": "a"})
    write_json(tmp_path / "record/models.json", {"payloads": {}})
    record = {"inputs": "record/inputs.json", "models": "record/models.json"}
    frozen, lock = s3._s2_artifacts(s2_config, record)
    assert frozen == tmp_path / "runs/frozen" and lock == {"payloads": {}}

    write_json(tmp_path / "record/inputs.json", {"producer_commit": "b"})
    with pytest.raises(ValueError, match="differs from its tracked copy"):
        s3._s2_artifacts(s2_config, record)


def test_u2_config_differs_from_s3_only_in_its_s2_record():
    default = s3.load_config()
    u2 = s3.load_config("configs/v2/s3-u2.yaml")
    assert default["config_file"] == "configs/v2/s3.yaml"
    assert u2["config_file"] == "configs/v2/s3-u2.yaml"
    assert default["s2_record"] == {
        "inputs": "reports/single-driver-v2/S2-inputs.json",
        "models": "reports/single-driver-v2/S2-models.json",
    }
    assert u2["s2_record"]["inputs"] != default["s2_record"]["inputs"]
    ignored = ("config_file", "s2_record")
    assert {k: v for k, v in u2.items() if k not in ignored} == {
        k: v for k, v in default.items() if k not in ignored
    }
    assert set(yaml.safe_load((ROOT / "configs/v2/s3.yaml").read_text())) == set(default) - {
        "config_file"
    }
