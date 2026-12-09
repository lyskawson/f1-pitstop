import pandas as pd
import pytest

from pitstop import n1_v1

RULES = {
    "primary_measure": {"false_alarm_limit_per_eligible_race": 0.5},
    "interval": {"level": 0.975},
    "bootstrap": {"draws": 200, "seed": 42},
}


def _frame(race, scores, labels):
    laps = range(1, len(scores) + 1)
    return pd.DataFrame(
        {
            "race_id": race,
            "driver_number": "1",
            "lap_number": list(laps),
            "y": labels,
            "score": scores,
            "target_lap": [lap + 1 for lap in laps],
        }
    )


def test_v1_frame_keeps_n1_keys_and_labels_and_counts_missing(tmp_path):
    n1 = _frame("2025_13_R", [0.1, 0.2, 0.3], [0, 1, 0])
    v1 = _frame("2025_13_R", [0.5, 0.6], [0, 1]).assign(split="test")
    other = _frame("2025_02_R", [0.9], [0]).assign(split="val")
    pd.concat([v1, other]).to_parquet(tmp_path / "predictions.parquet")
    frame, missing = n1_v1.v1_frame(tmp_path, n1)
    assert frame.score.tolist()[:2] == [0.5, 0.6]
    assert missing == 1
    assert frame.y.tolist() == [0, 1, 0]


def test_v1_frame_refuses_different_labels(tmp_path):
    n1 = _frame("2025_13_R", [0.1, 0.2], [0, 1])
    _frame("2025_13_R", [0.5, 0.6], [1, 0]).assign(split="test").to_parquet(
        tmp_path / "predictions.parquet"
    )
    with pytest.raises(ValueError, match="labels differ"):
        n1_v1.v1_frame(tmp_path, n1)


def test_compare_pairs_same_seed_with_own_thresholds():
    labels = [0, 0, 1, 0, 0, 0]
    races = ["2025_13_R", "2025_14_R"]
    n1 = pd.concat([_frame(r, [0.0, 0.9, 0.0, 0.0, 0.0, 0.0], labels) for r in races])
    v1 = pd.concat([_frame(r, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], labels) for r in races])
    result = n1_v1.compare(
        {"mlp_s42": n1}, {"mlp_s42": 0.5}, {"mlp_s42": v1}, {"mlp_s42": 0.5}, RULES, False
    )
    record = result["mlp_s42 n1 minus v1"]
    assert record["rows"] == 12 and record["races"] == 2 and record["changes"] == 2
    assert record["n1"]["timely"] == 2 and record["v1"]["timely"] == 0
    assert record["timely_rate"]["difference"] == 1.0
    assert record["outcome"] == "success"
    assert n1_v1.seed_means(result)["mlp"]["n1"]["timely_rate"] == 1.0


def test_compare_halts_on_leakage_alarm():
    frame = _frame("2025_13_R", [0.0, 0.9, 0.0], [0, 1, 0])
    result = n1_v1.compare(
        {"gru_s42": frame}, {"gru_s42": 0.5}, {"gru_s42": frame}, {"gru_s42": 0.5}, RULES, True
    )
    assert result["gru_s42 n1 minus v1"]["outcome"] == "halt"
