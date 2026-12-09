import numpy as np
import pandas as pd
import pytest
import yaml

from pitstop import n2a
from pitstop.contracts import FEATURES, KEY
from pitstop.ingest import ROOT
from pitstop.n2_data import GAIN, added_inputs, nearby_name, race_situation
from pitstop.s3_data import TRAFFIC, traffic_context

RACE_A, RACE_B = "2023_01_R", "2023_02_R"
NAN = np.nan
COLUMNS = ["race_id", "DriverNumber", "LapNumber", "Time", "PitInTime", "Position"]


def _laps():
    """Car 1 is the driver; T = 100, 200, 300, 400 in race A and 100, 200 in race B."""
    rows = [
        (RACE_A, "1", lap, 100.0 * lap, NAN, place) for lap, place in enumerate([5, 5, 4, 5], 1)
    ]
    rivals = {
        "7": (7, 250, 280),  # two places away at entry
        "8": (8, 260, 285),  # three places away
        "9": (9, 270, 290),  # four places away: never nearby
        "2": (4, 255, 282),  # race-local teammate one place away
        "6": (6, 350, 410),  # in-lap finishes after T(4)
        "11": (6, 395, 399),  # enters just before T(4)
        "12": (5, 450, 460),  # enters after every cutoff
    }
    for car, (place, entry, done) in rivals.items():
        rows += [(RACE_A, car, 1, 101, NAN, place), (RACE_A, car, 2, 201, NAN, place)]
        rows.append((RACE_A, car, 3, done, entry, place))
    rows += [(RACE_A, "10", 1, 102, NAN, 4), (RACE_A, "10", 2, 380, 370, 4)]  # generated in-lap
    # Race B: car 2 drives for another team and is now a rival.
    rows += [(RACE_B, "1", 1, 100, NAN, 3), (RACE_B, "1", 2, 200, NAN, 2)]
    rows += [(RACE_B, "2", 1, 101, NAN, 4), (RACE_B, "2", 2, 190, 150, 4)]
    laps = pd.DataFrame(rows, columns=COLUMNS)
    laps["FastF1Generated"] = laps.DriverNumber.eq("10") & laps.LapNumber.eq(2)
    return laps


def _roster():
    rows = [(RACE_A, car, "other") for car in ("6", "7", "8", "9", "10", "11", "12")]
    rows += [(RACE_A, "1", "red-bull"), (RACE_A, "2", "red-bull")]
    rows += [(RACE_B, "1", "red-bull"), (RACE_B, "2", "alpine")]
    return pd.DataFrame(rows, columns=["race_id", "driver_number", "team_id"])


def _pairs(*races):
    return pd.DataFrame({"race_id": list(races), "driver_number": ["1"] * len(races)})


def _prefix(laps, cutoff):
    prefix = laps.loc[laps.Time.le(cutoff)].copy()
    prefix.loc[prefix.PitInTime.gt(cutoff), "PitInTime"] = np.nan
    return prefix


def test_radius_boundary_teammates_future_and_generated_entries():
    result = race_situation(_laps(), _roster(), _pairs(RACE_A), radii=(2, 3))
    result = result.set_index("lap_number")
    # Lap 3: cars 7 (2 places) and 8 (3 places); 9 is 4 places away, 2 is a teammate.
    # Lap 4: 7, 8 and 11; car 6 has not finished its in-lap, 12 enters later, 10 is generated.
    assert result[nearby_name(2)].tolist() == [0, 0, 1, 2]
    assert result[nearby_name(3)].tolist() == [0, 0, 2, 3]
    assert result[GAIN].tolist() == [0, 0, 1, -1]
    assert result.nearby_candidates.tolist() == [0, 0, 3, 4]


def test_race_reset_and_race_local_teammates():
    result = race_situation(_laps(), _roster(), _pairs(RACE_A, RACE_B), radii=(2, 3))
    race_b = result.loc[result.race_id.eq(RACE_B)].set_index("lap_number")
    assert race_b[GAIN].tolist() == [0, 1]  # lap 1 has no previous position in this race
    assert race_b[nearby_name(2)].tolist() == [0, 1]  # car 2 is a rival in race B


def test_values_equal_truncated_data_at_every_cutoff():
    laps, roster = _laps(), _roster()
    full = race_situation(laps, roster, _pairs(RACE_A), radii=(2, 3)).set_index(list(KEY))
    columns = [GAIN, nearby_name(2), nearby_name(3)]
    for lap in range(1, 5):
        cutoff = 100.0 * lap
        part = race_situation(_prefix(laps, cutoff), roster, _pairs(RACE_A), radii=(2, 3))
        assert part.iloc[-1][columns].tolist() == full.loc[(RACE_A, "1", lap), columns].tolist()


def test_radius_two_reproduces_the_s3_definition():
    laps, roster = _laps(), _roster()
    focal = roster.loc[roster.driver_number.eq("1")]
    s3 = traffic_context(laps, roster, focal)
    mine = race_situation(laps, roster, focal[["race_id", "driver_number"]], radii=(2,))
    assert mine[list(KEY)].equals(s3[list(KEY)])
    assert np.array_equal(mine[[GAIN, nearby_name(2)]].to_numpy(), s3[list(TRAFFIC)].to_numpy())


def test_missing_lookback_lap_is_an_error():
    laps = _laps()
    laps = laps.loc[~(laps.DriverNumber.eq("1") & laps.LapNumber.eq(2))]
    with pytest.raises(ValueError, match="Unresolved N2 window"):
        race_situation(laps, _roster(), _pairs(RACE_A))


def _variant_inputs():
    samples = pd.DataFrame(
        {
            "row_id": np.arange(4),
            "race_id": [RACE_A] * 3 + [RACE_B],
            "driver_number": ["1"] * 4,
            "lap_number": [2, 3, 4, 2],
            "y": np.array([0, 1, 0, 0], dtype="int8"),
            "split": ["train", "train", "train", "val"],
        }
    )
    tabular = np.arange(4 * len(FEATURES), dtype="float32").reshape(4, -1)
    width = 3
    sequences = np.zeros((4, width, len(FEATURES) + 1), dtype="float32")
    sequences[..., -1] = 1
    for row, lap in enumerate(samples.lap_number):
        for step in range(width):
            if lap - (width - 1 - step) >= 1:
                sequences[row, step] = np.r_[tabular[row], 0]  # contents do not matter here
    sequences[:, -1, :-1] = tabular
    features = race_situation(_laps(), _roster(), _pairs(RACE_A, RACE_B), radii=(2, 3))
    return samples, {"tabular": tabular, "sequences": sequences}, features


def test_variant_appends_train_scaled_inputs_and_channels_before_is_pad():
    samples, arrays, features = _variant_inputs()
    tabular, sequences, preprocess = n2a.build_variant(samples, arrays, features, 3)
    assert preprocess["feature_order"] == [*FEATURES, *added_inputs(3)]
    assert np.array_equal(tabular[:, : len(FEATURES)], arrays["tabular"])
    assert sequences.shape == (4, 3, len(FEATURES) + 3)
    assert np.array_equal(sequences[..., -1], arrays["sequences"][..., -1])
    assert np.array_equal(sequences[:, -1, :-1], tabular)
    # Train rows are race A laps 2-4: gain 0, 1, -1 and k = 3 counts 0, 2, 3.
    scaling = preprocess["scaling"]
    assert scaling["mean"] == pytest.approx([0, 5 / 3])
    # Lap 1 of race A is a real window step without its own sample row; padding stays zero.
    lap1 = (0 - scaling["mean"][0]) / scaling["scale"][0]
    assert sequences[0, 1, len(FEATURES)] == pytest.approx(lap1)
    assert (sequences[0, 0, len(FEATURES) : -1] == 0).all()


def test_scaler_ignores_validation_rows():
    samples, arrays, features = _variant_inputs()
    changed = features.copy()
    changed.loc[changed.race_id.eq(RACE_B), nearby_name(3)] = 99
    first = n2a.build_variant(samples, arrays, features, 3)[2]["scaling"]
    second = n2a.build_variant(samples, arrays, changed, 3)[2]["scaling"]
    assert first == second


def test_missing_input_for_a_real_window_step_is_refused():
    samples, arrays, features = _variant_inputs()
    gone = features.loc[~(features.race_id.eq(RACE_A) & features.lap_number.eq(1))]
    with pytest.raises(ValueError, match="real v1 window step"):
        n2a.build_variant(samples, arrays, gone, 2)


def test_networks_are_the_v1_final_configs_with_only_the_input_size_changed():
    config = n2a.load_config()
    assert config["splits"] == ["train", "val"]
    assert config["radii"] == [2, 3]
    names = n2a.model_names(config)
    assert len(names) == 9
    for name in names:
        family = name.partition("_s")[0]
        model = n2a.resolved_config(config, name)
        final = yaml.safe_load((ROOT / f"configs/final/{family}.yaml").read_text())
        width = 17 if family == "mlp" else 18
        assert model["architecture"] == final["architecture"] | {"input_size": width}
        assert model["training"] == final["training"]
        assert {k: v for k, v in model.items() if k not in ("architecture", "name", "seed")} == {
            k: v
            for k, v in final.items()
            if k not in ("architecture", "data", "output_dir", "seed")
        } | {"training": final["training"]}


def test_focal_rows_use_the_roster_driver_identity():
    roster = pd.DataFrame(
        [(RACE_A, "1", "max-verstappen"), (RACE_B, "33", "max-verstappen"), (RACE_B, "1", "x")],
        columns=["race_id", "driver_number", "driver_id"],
    )
    samples = pd.DataFrame({"race_id": [RACE_A, RACE_B, RACE_B], "driver_number": ["1", "1", "33"]})
    assert n2a._focal_rows(samples, roster, "max-verstappen").tolist() == [True, False, True]
