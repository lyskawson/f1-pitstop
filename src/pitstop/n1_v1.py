"""Experiment 2 (N1) versus experiment 1 (v1): the same network on Verstappen's test laps.

Reads only saved files: the N1 test predictions in `runs/v2/n1/test/` and the frozen v1 runs
listed in `reports/test-v1-freeze.json`. Nothing is trained or rescored. Each N1 network seed is
paired with the v1 run of the same architecture and seed, on identical keys and labels, each with
its own frozen threshold. Rules (primary measure, interval, bootstrap) come from the U2 freeze, as
in N1. The comparison was specified in reports/single-driver-v2/N1-v1-comparison.md before the
N1 test block was scored.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from pitstop import n1, u3
from pitstop.contracts import KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import digest
from pitstop.u3_metrics import (
    false_alarms_per_race,
    outcome,
    paired_timely_bootstrap,
    race_timing,
    timely_rate,
)

V1_FREEZE = "reports/test-v1-freeze.json"
OUTPUT = "runs/v2/n1/v1-comparison.json"
# metrics.json gained the test metrics after the v1 freeze, so it is not compared.
FROZEN_FILES = ("config.yaml", "model.pt", "threshold.json")


def v1_runs(freeze_path=V1_FREEZE, runs_dir="runs"):
    """Return {"mlp_s42": run folder, ...} for the frozen v1 networks, checking their hashes."""
    record = read_json(ROOT / freeze_path)
    found = {}
    for run_id, hashes in record["runs"].items():
        _, model, seed, _ = run_id.split("_")
        if model not in n1.NETWORKS:
            continue
        folder = ROOT / runs_dir / run_id
        for file in FROZEN_FILES:
            expected = hashes[file]
            if digest(folder / file) != expected:
                raise ValueError(f"v1 run file differs from the freeze: {run_id}/{file}")
        # No hash of the test predictions was recorded, so they must reproduce the reported AP.
        test = pd.read_parquet(folder / "predictions.parquet").query("split == 'test'")
        reported = read_json(folder / "metrics.json")["splits"]["test"]["overall"]
        if not np.isclose(
            average_precision_score(test.y, test.score), reported["average_precision"]
        ):
            raise ValueError(f"v1 test predictions do not reproduce the reported AP: {run_id}")
        found[f"{model}_{seed}"] = folder
    return found


def v1_frame(folder, n1_frame):
    """v1 test scores on exactly the N1 keys, with the N1 labels and columns."""
    v1 = pd.read_parquet(folder / "predictions.parquet")
    v1 = v1.loc[v1.split.eq("test"), [*KEY, "y", "score"]]
    merged = n1_frame.drop(columns="score").merge(
        v1, on=KEY, how="left", suffixes=("", "_v1"), validate="one_to_one"
    )
    missing = merged.score.isna()
    if (merged.loc[~missing, "y"] != merged.loc[~missing, "y_v1"]).any():
        raise ValueError("N1 and v1 labels differ on common keys")
    return merged.drop(columns="y_v1"), int(missing.sum())


def compare(n1_frames, n1_thresholds, v1_frames, v1_thresholds, rules, leakage_alarm):
    """Per seed: N1 minus v1 timely rate, U1 outcome, and each side's alert counts."""
    limit = rules["primary_measure"]["false_alarm_limit_per_eligible_race"]
    result = {}
    for name, left in n1_frames.items():
        right = v1_frames[name]
        common = left.score.notna() & right.score.notna()
        left, right = left[common], right[common]
        paired = paired_timely_bootstrap(
            left,
            right,
            n1_thresholds[name],
            v1_thresholds[name],
            draws=rules["bootstrap"]["draws"],
            seed=rules["bootstrap"]["seed"],
            level=rules["interval"]["level"],
        )
        sides = {}
        for side, frame, threshold in (
            ("n1", left, n1_thresholds[name]),
            ("v1", right, v1_thresholds[name]),
        ):
            _, counts = race_timing(frame, threshold)
            sides[side] = {
                "threshold": float(threshold),
                "timely": int(counts[:, 0].sum()),
                "alerts": int(counts[:, 2].sum()),
                "false_alarms": int(counts[:, 3].sum()),
                "timely_rate": timely_rate(counts),
                "false_alarms_per_race": false_alarms_per_race(counts),
            }
        result[f"{name} n1 minus v1"] = {
            "rows": int(common.sum()),
            "races": int(left.race_id.nunique()),
            "changes": int(left.y.sum()),
            **sides,
            "timely_rate": paired,
            "outcome": outcome(paired, sides["n1"]["false_alarms_per_race"], limit, leakage_alarm),
        }
    return result


def seed_means(comparisons):
    """Plain mean over seeds per architecture (descriptive)."""
    means = {}
    for family in n1.NETWORKS:
        rows = [v for k, v in comparisons.items() if k.startswith(f"{family}_s")]
        if not rows:
            continue
        means[family] = {
            side: {
                key: float(np.mean([r[side][key] for r in rows]))
                for key in ("timely_rate", "false_alarms_per_race")
            }
            for side in ("n1", "v1")
        } | {"outcomes": [r["outcome"] for r in rows]}
    return means


def run(config):
    test_dir = ROOT / config["paths"]["runs"] / n1.TEST
    result = read_json(test_dir / "result.json")
    rules = read_json(ROOT / u3.load_config(config["u3_config"])["freeze"])
    rules = {key: rules[key] for key in ("primary_measure", "interval", "bootstrap")}
    leakage = bool(result["leakage_audit"]["required"])
    folders = v1_runs()
    n1_frames, n1_thresholds, v1_frames, v1_thresholds, unmatched = {}, {}, {}, {}, {}
    frozen = read_json(ROOT / config["freeze"])
    for name in sorted(folders):
        n1_frames[name] = pd.read_parquet(test_dir / f"{name}.parquet")
        n1_thresholds[name] = frozen["models"][name]["threshold"]
        v1_frames[name], unmatched[name] = v1_frame(folders[name], n1_frames[name])
        v1_thresholds[name] = read_json(folders[name] / "threshold.json")["threshold"]
    comparisons = compare(n1_frames, n1_thresholds, v1_frames, v1_thresholds, rules, leakage)
    output = {
        "n1_test_result_sha256": digest(test_dir / "result.json"),
        "n1_freeze_sha256": digest(ROOT / config["freeze"]),
        "v1_freeze_sha256": digest(ROOT / V1_FREEZE),
        "v1_runs": {name: Path(folder).name for name, folder in folders.items()},
        "n1_keys_without_v1_score": unmatched,
        "rules": rules,
        "leakage_alarm": leakage,
        "comparisons": comparisons,
        "seed_means": seed_means(comparisons),
    }
    write_json(ROOT / OUTPUT, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=n1.CONFIG)
    args = parser.parse_args()
    output = run(n1.load_config(args.config))
    print(json.dumps(output["seed_means"], indent=2))


if __name__ == "__main__":
    main()
