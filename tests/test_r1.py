import json

import numpy as np
import pandas as pd
import pytest
import torch

from pitstop import r1
from pitstop.contracts import SEQ_CHANNELS, WINDOW

RACES = {"2022_01_R": "train", "2024_05_R": "train", "2025_03_R": "val", "2025_20_R": "test"}


def _samples(laps=(1, 2, 3, 5, 6)):
    rows = [
        (race, driver, lap, split)
        for race, split in RACES.items()
        for driver in ("1", "16")
        for lap in laps
    ]
    samples = pd.DataFrame(rows, columns=["race_id", "driver_number", "lap_number", "split"])
    samples.insert(0, "row_id", np.arange(len(samples)))
    samples["y"] = samples.lap_number.isin((2, 5)).astype("int8")
    return samples


def _windows(n, rng):
    x = rng.normal(size=(n, WINDOW, len(SEQ_CHANNELS))).astype("float32")
    pad = np.zeros((n, WINDOW), dtype=bool)
    pad[:, : WINDOW - 4] = rng.random((n, 1)) < 0.5  # some windows start with padded steps
    x[..., -1] = pad
    x[pad, :-1] = 0
    return x


def test_paper_target_is_our_label_of_the_previous_lap_by_key():
    samples = _samples()
    keep, y = r1.paper_target(samples)
    kept = samples[keep]
    # lap 1 has no lap 0 row; lap 5 has no lap 4 row (a gap), so both are dropped
    assert set(kept.lap_number) == {2, 3, 6}
    assert (y == kept.lap_number.isin((3, 6)).to_numpy()).all()  # in-laps after a label 1
    assert len(y) == len(samples) // 5 * 3


def test_paper_target_never_crosses_drivers_or_races():
    samples = _samples(laps=(1, 2))
    samples["y"] = np.where(samples.lap_number.eq(2), 1, 0).astype("int8")
    keep, y = r1.paper_target(samples)
    assert keep.sum() == len(samples) // 2 and y.sum() == 0  # each lap 2 takes its own lap 1


def test_smote_count_values_and_padding():
    rng = np.random.default_rng(0)
    x = _windows(60, rng)
    y = np.r_[np.ones(10), np.zeros(50)].astype("int8")
    new_x, new_y = r1.smote(x, y, 5, 1.0, np.random.default_rng(1))
    assert len(new_y) == 100 and new_y.sum() == 50 and (new_x[:60] == x).all()
    synthetic = new_x[60:]
    lo = x[:10].min(axis=0)
    hi = x[:10].max(axis=0)
    real = synthetic[..., -1] == 0
    assert ((synthetic >= lo - 1e-6) | ~real[..., None]).all()
    assert ((synthetic <= hi + 1e-6) | ~real[..., None]).all()
    assert np.isin(synthetic[..., -1], (0, 1)).all()
    assert (synthetic[synthetic[..., -1] == 1][:, :-1] == 0).all()


def test_smote_points_lie_between_a_window_and_a_minority_neighbour():
    rng = np.random.default_rng(3)
    x = np.zeros((8, 2, 2), dtype="float32")
    x[:4, :, 0] = np.arange(4)[:, None]  # minority on a line
    x[4:, :, 0] = 100
    y = np.r_[np.ones(4), np.zeros(4)].astype("int8")
    new_x, _ = r1.smote(x, y, 1, 2.0, rng)
    values = new_x[4 + 4 :, 0, 0]
    assert len(values) == 4 and ((values >= 0) & (values <= 3)).all()  # never toward majority


def _config():
    return r1.load_config()


def _fake_lap_times(config, races):
    """Lap time 90 s, in-laps (lap 3 and 6) 100 s, lap 4 missing; change from lap t-1."""
    rows = [
        (race, driver, lap, 100.0 if lap in (3, 6) else (np.nan if lap == 4 else 90.0))
        for race in races
        for driver in ("1", "16")
        for lap in range(1, 41)
    ]
    table = pd.DataFrame(rows, columns=["race_id", "driver_number", "lap_number", "lap_time_s"])
    table["delta_lap_time_s"] = table.groupby(["race_id", "driver_number"]).lap_time_s.diff()
    return table


@pytest.fixture
def fake_laps(monkeypatch):
    monkeypatch.setattr(r1, "raw_lap_times", _fake_lap_times)


def test_pre_gate_arms_refuse_test_rows():
    config, rng = _config(), np.random.default_rng(0)
    samples = _samples()
    with pytest.raises(ValueError):
        r1.arm_data(config, "R2", 42, samples, _windows(len(samples), rng))


@pytest.mark.parametrize("arm", r1.PRE_GATE)
def test_pre_gate_split_builder(arm, fake_laps):
    config, rng = _config(), np.random.default_rng(0)
    samples = _samples(laps=range(1, 41))
    samples = samples[samples.split.ne("test")].reset_index(drop=True)
    x = _windows(len(samples), rng)
    x_train, y_train, x_val, y_val, keys, info = r1.arm_data(config, arm, 42, samples, x)
    assert not keys.race_id.str.startswith("2025_2").any()
    if config["arms"][arm]["validation"] == "chronological":
        assert set(keys.split) == {"val"} and len(y_train) == info["real_train_windows"]
        assert x_train.shape[1] == WINDOW
    else:
        assert set(keys.split) == {"train"}  # random windows of 2022-2024 races
        assert y_train.mean() == 0.5 and len(y_train) > info["real_train_windows"]
        assert abs(len(y_val) / (len(y_val) + info["real_train_windows"]) - 0.2) < 0.01
    if config["arms"][arm]["model"] == "bilstm":
        assert x_train.shape[1] == config["bilstm"]["window"] == x_val.shape[1]
    assert x_train.shape[2] == x_val.shape[2] == r1.input_size(config, arm)
    assert ("lap_inputs" in info) == config["arms"][arm]["lap_time"]


def test_r4_test_draw_is_fixed_and_disjoint(fake_laps):
    config, rng = _config(), np.random.default_rng(0)
    samples = _samples(laps=range(1, 41))
    x = _windows(len(samples), rng)
    first, first_test, info = r1.r4_split(config, samples, x, 42)
    _, second_test, _ = r1.r4_split(config, samples, x, 43)
    assert first_test.equals(second_test)  # test keys shared by the seeds
    assert "test" in set(first_test.split)
    assert first[4].merge(first_test, on=["race_id", "driver_number", "lap_number"]).empty
    assert first[0].shape[1:] == (config["bilstm"]["window"], r1.input_size(config, "R4"))
    assert info["lap_inputs"]["fit_rows"] == info["real_train_windows"]  # train rows only


def test_lap_inputs_fill_scale_on_training_rows_and_keep_padding(fake_laps):
    config, rng = _config(), np.random.default_rng(0)
    samples = _samples(laps=range(1, 41))
    x = _windows(len(samples), rng)
    fit_rows = samples.split.eq("train").to_numpy()
    joined, stats = r1.with_lap_inputs(config, samples, x, fit_rows=fit_rows)
    assert joined.shape == (len(samples), WINDOW, len(SEQ_CHANNELS) + 2)
    assert (joined[..., -1] == x[..., -1]).all() and (joined[..., :-3] == x[..., :-1]).all()
    assert (joined[x[..., -1] == 1][:, -3:-1] == 0).all()  # padded steps stay zero
    assert stats["fit_rows"] == fit_rows.sum()
    assert stats["fill_median"][0] == 90.0 and stats["missing_on_fit_rows"][0] > 0
    lap_time = joined[:, -1, -3] * stats["scale"][0] + stats["mean"][0]
    laps = samples.lap_number.to_numpy()
    assert np.allclose(lap_time[laps == 3], 100) and np.allclose(lap_time[laps == 4], 90)
    again, _ = r1.with_lap_inputs(config, samples, x, stats=stats)  # scoring reuses the stats
    assert (again == joined).all()


def test_raw_lap_times_are_not_masked(tmp_path, monkeypatch):
    laps = pd.DataFrame(
        {
            "race_id": ["2022_01_R"] * 3,
            "DriverNumber": pd.array(["1"] * 3, dtype="string"),
            "LapNumber": [1, 2, 3],
            "LapTime": [91.0, 104.5, 120.0],  # lap 2 is an in-lap, lap 3 an out-lap
            "FastF1Generated": [False, False, False],
        }
    )
    (tmp_path / "raw").mkdir()
    laps.to_parquet(tmp_path / "raw" / "laps.parquet")
    monkeypatch.setattr(r1, "ROOT", tmp_path)
    table = r1.raw_lap_times({"v1": {"raw": "raw"}}, ["2022_01_R"])
    assert table.lap_time_s.tolist() == [91.0, 104.5, 120.0]
    assert np.isnan(table.delta_lap_time_s[0]) and table.delta_lap_time_s[1] == 13.5


def test_bilstm_output_shape():
    config = _config()["bilstm"]
    model = r1.BiLSTM(len(SEQ_CHANNELS), config["hidden"], config["dropout"])
    out = model(torch.zeros(7, config["window"], len(SEQ_CHANNELS)))
    assert out.shape == (7,)
    sizes = [layer.hidden_size for layer in model.layers]
    assert sizes == [256, 128, 64] and all(layer.bidirectional for layer in model.layers)


def test_measures_and_bootstrap():
    rows = pd.DataFrame(
        {
            "race_id": ["a"] * 4 + ["b"] * 4,
            "y": [1, 0, 0, 0, 1, 1, 0, 0],
            "score": [0.9, 0.2, 0.6, 0.1, 0.8, 0.3, 0.4, 0.1],
        }
    )
    point = r1.measures(rows.y, rows.score, 0.5)
    assert point["precision"] == 2 / 3 and point["recall"] == 2 / 3
    assert point["f1"] == pytest.approx(2 / 3)
    result = r1.bootstrap(rows, 0.5, "race", 50, 42)
    assert result["unit"] == "race" and "auc_pr" in result["intervals"]


def _approval_config(tmp_path, monkeypatch):
    monkeypatch.setattr(r1, "ROOT", tmp_path)
    monkeypatch.setattr(r1.n2a, "_tracked_and_committed", lambda path: None)
    (tmp_path / "freeze.json").write_text("{}")
    return {"freeze": "freeze.json", "paths": {"test_marker": "m.json", "test": "test"}}


def test_approval_must_bind_the_freeze(tmp_path, monkeypatch):
    config = _approval_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        r1.approval_record(config, None)
    record = {"block": "test", "reference": "human", "r1_freeze_sha256": "0" * 64}
    (tmp_path / "a.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        r1.approval_record(config, "a.json")
    record["r1_freeze_sha256"] = r1.digest(tmp_path / "freeze.json")
    (tmp_path / "a.json").write_text(json.dumps(record))
    assert r1.approval_record(config, "a.json")["reference"] == "human"


def test_marker_refuses_a_second_scoring(tmp_path, monkeypatch):
    config = _approval_config(tmp_path, monkeypatch)
    r1.claim_test_run(config, {"reference": "human"})
    assert (tmp_path / "m.json").exists()
    with pytest.raises(FileExistsError):
        r1.claim_test_run(config, {"reference": "human"})


def test_post_gate_phases_need_an_approval(tmp_path, monkeypatch):
    config = _approval_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        r1.fit_r4(config, 42, None)
    with pytest.raises(ValueError):
        r1.score_test(config, None)


def test_permutation_drops_find_the_informative_input():
    from pitstop import r1_inputs

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3, len(SEQ_CHANNELS))).astype("float32")
    x[..., -1] = 0
    y = (x[:, -1, 0] > 1).astype(int)  # only input 0 at lap t matters

    def score(data):
        return 1 / (1 + np.exp(-5 * (data[:, -1, 0] - 1)))

    base, drops = r1_inputs.permutation_drops(score, x, y, 2, 0)
    assert base == 1.0
    assert max(drops, key=drops.get) == r1_inputs.FEATURES[0]
    assert all(abs(v) < 1e-12 for k, v in drops.items() if k != r1_inputs.FEATURES[0])
