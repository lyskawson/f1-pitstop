import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from pitstop import n2a, n2b
from pitstop.contracts import FEATURES
from pitstop.dataset import SCALED
from pitstop.ingest import ROOT
from pitstop.metrics import select_threshold
from pitstop.n2_data import added_inputs

RACES = ["2022_01_R", "2023_01_R", "2024_01_R", "2025_01_R"]


def _config():
    return yaml.safe_load((ROOT / n2b.CONFIG).read_text())


def _samples():
    rows = []
    for race in RACES:
        for driver in ("1", "16"):
            for lap in (1, 2, 3):
                rows.append((race, driver, lap))
    samples = pd.DataFrame(rows, columns=["race_id", "driver_number", "lap_number"])
    samples.insert(0, "row_id", np.arange(len(samples)))
    samples["split"] = np.where(samples.race_id.str.startswith("2025"), "val", "train")
    samples["y"] = (samples.lap_number == 2).astype("int8")
    return samples


def test_folds_never_train_on_the_validated_season():
    config, samples = _config(), _samples()
    focal = samples.driver_number.eq("1").to_numpy()
    for fold, spec in config["folds"].items():
        rows = n2b.fold_rows(config, samples, focal, fold)
        season = samples.race_id.str[:4].to_numpy()
        assert set(season[rows["validate"]]) == {spec["validate"]}
        assert spec["validate"] not in set(season[rows["pretrain"]])
        assert spec["validate"] not in set(season[rows["fine_tune"]])
        assert (rows["fine_tune"] <= focal).all() and (rows["validate"] <= focal).all()
        assert rows["pretrain"].sum() == 18 and rows["fine_tune"].sum() == 9


def test_test_rows_cannot_enter_a_fold():
    config, samples = _config(), _samples()
    samples.loc[samples.race_id.eq("2025_01_R"), "split"] = "test"
    with pytest.raises(ValueError):
        n2b.fold_rows(config, samples, np.ones(len(samples), bool), "fold1")


def test_config_fixes_the_fold_design_and_rules():
    config = _config()
    assert [f["validate"] for f in config["folds"].values()] == ["2022", "2023", "2024", "2025"]
    assert [f["pretrain"] for f in config["folds"].values()] == ["new"] * 3 + ["stage_a"]
    assert config["fine_tuning"] == {"learning_rate_factor": 0.1, "max_epochs": 30}
    assert config["selection"]["epoch_tie_break"] == "smaller"
    assert config["selection"]["threshold_tie_break"] == "larger"


def _arrays(n=6, width=3, seed=0):
    rng = np.random.default_rng(seed)
    tabular = rng.normal(size=(n, len(FEATURES) + 2)).astype("float32")
    sequences = rng.normal(size=(n, width, len(FEATURES) + 3)).astype("float32")
    sequences[..., -1] = 0
    sequences[:, 0, :] = 0
    sequences[:, 0, -1] = 1  # first step padded
    return {"tabular": tabular, "sequences": sequences}


def _scaling(mean, scale):
    _, columns = n2b._scaled_columns(3)
    return {"columns": columns, "mean": [mean] * len(columns), "scale": [scale] * len(columns)}


def test_rescaling_round_trip_keeps_padding_and_unscaled_channels():
    arrays = _arrays()
    real = arrays["sequences"][..., -1] == 0
    old, new = _scaling(1.0, 2.0), _scaling(-3.0, 0.5)
    moved = n2b.rescale(arrays, real, old, new, 3)
    back = n2b.rescale(moved, real, new, old, 3)
    for kind in arrays:
        np.testing.assert_allclose(back[kind], arrays[kind], atol=1e-5)
    assert (moved["sequences"][:, 0] == arrays["sequences"][:, 0]).all()  # padding untouched
    index, _ = n2b._scaled_columns(3)
    fixed = [i for i in range(len(FEATURES) + 2) if i not in index]
    assert np.array_equal(moved["tabular"][:, fixed], arrays["tabular"][:, fixed])
    assert len(index) == len(SCALED) + 2


def test_fold_scaling_uses_only_pretraining_rows_and_standardizes_them():
    arrays = _arrays(n=8)
    stage = _scaling(0.5, 2.0)
    rows = np.array([True] * 5 + [False] * 3)
    scaling = n2b.fold_scaling(arrays, rows, stage, 3)
    changed = {k: v.copy() for k, v in arrays.items()}
    changed["tabular"][~rows] = 99
    assert n2b.fold_scaling(changed, rows, stage, 3) == scaling
    real = arrays["sequences"][..., -1] == 0
    scaled = n2b.rescale(arrays, real, stage, scaling, 3)
    index, _ = n2b._scaled_columns(3)
    np.testing.assert_allclose(scaled["tabular"][rows][:, index].mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(scaled["tabular"][rows][:, index].std(axis=0), 1, atol=1e-5)


def test_appended_inputs_with_frozen_scaling_equal_the_stage_a_construction():
    samples = _samples().drop(columns="y").assign(y=np.int8(0))
    width = 3
    n = len(samples)
    tabular = np.arange(n * len(FEATURES), dtype="float32").reshape(n, -1)
    sequences = np.zeros((n, width, len(FEATURES) + 1), dtype="float32")
    sequences[..., -1] = 1
    laps = n2a.window_laps(samples, width)
    for row in range(n):
        for step in range(width):
            if laps[row, step] >= 1:
                sequences[row, step] = np.r_[tabular[row] * 0 + step, 0]
    sequences[:, -1, :-1] = tabular
    features = samples[["race_id", "driver_number", "lap_number"]].copy()
    rng = np.random.default_rng(1)
    for name in added_inputs(3):
        features[name] = rng.integers(0, 4, size=n).astype(float)
    arrays = {"tabular": tabular, "sequences": sequences}
    expected_tab, expected_seq, preprocess = n2a.build_variant(samples, arrays, features, 3)
    built = n2b.append_inputs(samples, arrays, features, 3, preprocess["scaling"])
    assert np.array_equal(built["tabular"], expected_tab)
    assert np.array_equal(built["sequences"], expected_seq)


def _mlp_config():
    final = yaml.safe_load((ROOT / "configs/final/mlp.yaml").read_text())
    model = {k: v for k, v in final.items() if k not in ("data", "output_dir")}
    model["architecture"] = model["architecture"] | {"input_size": 4, "hidden_sizes": [8, 4]}
    model["training"] = model["training"] | {"batch_size": 16, "max_epochs": 6, "patience": 6}
    return model | {"seed": 42}


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)).astype("float32")
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 1).astype("int8")
    return x, y


def test_fixed_epoch_loop_reproduces_the_v1_training_loop():
    from pitstop.train import fit_torch

    model = _mlp_config()
    x, y = _data()
    xv, yv = _data(seed=1)
    state, history = fit_torch(model, x, y, xv, yv)
    best = history[-1]["best_epoch"]
    module = n2b.pretrain(model, x, y, best)
    assert n2b._state_equal(module.state_dict(), state)


def test_fine_tuning_scores_every_epoch_from_zero_at_a_tenth_of_the_rate(monkeypatch):
    model = _mlp_config()
    x, y = _data()
    module = n2b.pretrain(model, x, y, 2)
    before = n2b.scores(module, x)
    rates = []
    original = torch.optim.AdamW

    def spy(params, lr, weight_decay):
        rates.append(lr)
        return original(params, lr=lr, weight_decay=weight_decay)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    _, curve = n2b.fine_tune(_config(), model, module, x[:40], y[:40], 3, x)
    assert len(curve) == 4
    assert np.array_equal(curve[0], before)
    assert not np.array_equal(curve[3], before)
    assert rates == [pytest.approx(model["training"]["learning_rate"] * 0.1)]


def test_choose_takes_the_best_pooled_ap_with_ties_to_the_smaller_epoch():
    rows = pd.DataFrame({"y": [0, 1, 0, 1]})
    good = np.array([0.1, 0.9, 0.2, 0.8])
    bad = np.array([0.9, 0.1, 0.8, 0.2])
    parts = [
        ("fold1", rows.iloc[:2], np.stack([bad[:2], good[:2], good[:2]])),
        ("fold2", rows.iloc[2:], np.stack([bad[2:], good[2:], good[2:]])),
    ]
    chosen = n2b.choose(_config(), parts)
    assert chosen["epochs"] == 1
    assert chosen["pooled_ap_curve"][1] == chosen["pooled_ap_curve"][2] == 1.0
    threshold, f1 = select_threshold(rows.y.to_numpy(), good)
    assert (chosen["threshold"], chosen["pooled_f1"]) == (threshold, f1)


def test_test_run_needs_an_approval_and_runs_once(tmp_path):
    config = _config()
    with pytest.raises(ValueError, match="approval"):
        n2b.approval_record(config, None)
    config["paths"] = {
        "test_marker": str(tmp_path / "test.started.json"),
        "test": str(tmp_path / "test"),
    }
    n2b.claim_test_run(config, {"reference": "x"})
    with pytest.raises(FileExistsError):
        n2b.claim_test_run(config, {"reference": "x"})
