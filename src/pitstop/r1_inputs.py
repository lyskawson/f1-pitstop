"""Which inputs of lap t carry the in-lap signal in R1 (no raw lap time)? Validation rows only.

On 2025 rounds 1-12 (the R1 validation rows, paper target) and the frozen R1 GRU seeds:
- the mean of each v1 input at lap t (unscaled) on in-lap rows and on other rows, and the
  difference in training standard deviations; the same for the change from lap t-1 to lap t;
- permutation importance: the drop of validation AP when the lap-t value (the last window
  step) of one input is shuffled across rows, mean over seeds and repeats.
Nothing is trained; the test split is not read.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score

from pitstop import r1
from pitstop.contracts import FEATURES
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import digest

OUTPUT = "reports/paper-replication/R1-input-signal.json"


def unscale(config, x_last):
    """v1 inputs of lap t in their own units (one-hot and flags are not scaled)."""
    scaling = read_json(ROOT / config["v1"]["processed"] / "preprocess.json")["scaling"]
    values = x_last[:, : len(FEATURES)].astype("float64").copy()
    for name, mean, scale in zip(
        scaling["columns"], scaling["mean"], scaling["scale"], strict=True
    ):
        column = FEATURES.index(name)
        values[:, column] = values[:, column] * scale + mean
    return values, scaling


def contrasts(config, x, y):
    """Per input: mean at lap t, and mean change from lap t-1, on in-lap and other rows.

    Differences are in training standard deviations. Changes use rows whose lap t-1 step is real.
    """
    values, scaling = unscale(config, x[:, -1])
    previous, _ = unscale(config, x[:, -2])
    has_previous = x[:, -2, -1] == 0
    scale = dict(zip(scaling["columns"], scaling["scale"], strict=True))
    change, y_change = (values - previous)[has_previous], y[has_previous]
    result = {}
    for column, name in enumerate(FEATURES):
        sd = scale.get(name, 1.0)
        in_lap, other = values[y == 1, column].mean(), values[y == 0, column].mean()
        step_in, step_other = (
            change[y_change == 1, column].mean(),
            change[y_change == 0, column].mean(),
        )
        result[name] = {
            "mean_in_lap": float(in_lap),
            "mean_other": float(other),
            "difference_in_training_sd": float((in_lap - other) / sd),
            "mean_change_in_lap": float(step_in),
            "mean_change_other": float(step_other),
            "change_difference_in_training_sd": float((step_in - step_other) / sd),
        }
    return result


def permutation_drops(score_fn, x, y, repeats, seed):
    """AP drop when lap t of one input is shuffled across rows (earlier steps unchanged)."""
    base = average_precision_score(y, score_fn(x))
    rng = np.random.default_rng(seed)
    drops = {}
    for column, name in enumerate(FEATURES):
        values = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[:, -1, column] = rng.permutation(x[:, -1, column])
            values.append(base - average_precision_score(y, score_fn(shuffled)))
        drops[name] = float(np.mean(values))
    return float(base), drops


def run(config, repeats=5, seed=42):
    samples, x = r1.load_block(config, ("val",))
    keep, y = r1.paper_target(samples)
    x = x[keep]
    record = read_json(ROOT / config["freeze"])
    seeds = {}
    for s in config["seeds"]:
        folder = ROOT / record["models"][f"R1_s{s}"]["model_dir"]
        base, drops = permutation_drops(
            lambda data, folder=folder: r1.score(config, folder, data), x, y, repeats, seed
        )
        seeds[f"s{s}"] = {"validation_ap": base, "ap_drop": drops}
    mean_drop = {
        name: float(np.mean([v["ap_drop"][name] for v in seeds.values()])) for name in FEATURES
    }
    result = {
        "note": "R1 GRU seeds on 2025 rounds 1-12 (validation, paper target); test not read",
        "r1_freeze_sha256": digest(ROOT / config["freeze"]),
        "rows": len(y),
        "in_laps": int(y.sum()),
        "permutation": {"repeats": repeats, "seed": seed, "shuffled": "lap t (last step)"},
        "inputs_at_lap_t": contrasts(config, x, y),
        "per_seed": seeds,
        "mean_ap_drop": dict(sorted(mean_drop.items(), key=lambda item: -item[1])),
    }
    write_json(ROOT / OUTPUT, result)
    return result["mean_ap_drop"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=r1.CONFIG)
    args = parser.parse_args()
    print(json.dumps(run(r1.load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
