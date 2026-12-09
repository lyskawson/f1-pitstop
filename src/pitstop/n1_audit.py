"""D8 leakage audit for an N1 alarm on 2025 rounds 1-12 (a separate file keeps n1.py frozen).

For every race in a triggering group, recompute all 17 inputs of every scored row from the full
field truncated at T(t), check that the rebuilt scaled rows and windows equal the frozen N1
inputs, and rescore the triggering models from their frozen files.
"""

import argparse
import time

import numpy as np

from pitstop import n1, s3, u3
from pitstop.contracts import KEY
from pitstop.ingest import ROOT, read_json, write_json
from pitstop.s2_data import digest

GROUPS = {
    "overall": lambda rows: rows.race_id,
    "green": lambda rows: rows.race_id[~(rows.sc | rows.vsc)],
    "sc_vsc": lambda rows: rows.race_id[rows.sc | rows.vsc],
    "special_tyre_rule": lambda rows: rows.race_id[rows.special_tyre_rule],
}


def audit(config):
    """Audit every race of each historical D8 trigger; refuses to overwrite an existing audit."""
    import pandas as pd

    start = time.perf_counter()
    runs = ROOT / config["paths"]["runs"]
    output = runs / "historical-d8-audit.json"
    if output.exists():
        raise FileExistsError(f"Audit already written: {output}")
    record = n1.freeze_check(config)
    result = read_json(runs / "historical/result.json")
    triggers = result["leakage_audit"]["triggers"]
    samples, arrays = n1.verified_inputs(config)
    keep = samples.block.eq("historical").to_numpy()
    frozen = samples.loc[keep].reset_index(drop=True)
    frozen_x = {kind: x[keep] for kind, x in arrays.items()}

    u3_config = u3.load_config(config["u3_config"])
    u2_freeze, s2_config = u3.freeze_check(u3_config)
    races = u3.block_race_list(s2_config, u3_config["blocks"]["historical"])
    built = u3.build_block(s2_config, "historical", races)
    rows = built["rows"].reset_index(drop=True)
    x = u3.matrices(rows, u2_freeze, u3_config["candidate"])[config["bundle"]]
    windows = n1.build_windows(x, n1.window_sources(rows, config["window"]))

    audited = sorted({race for t in triggers for race in GROUPS[t["group"]](frozen).unique()})
    report = {"triggers": triggers, "freeze_sha256": digest(ROOT / config["freeze"]), "races": {}}
    for race in audited:
        mine = rows.race_id.eq(race).to_numpy()
        theirs = frozen.race_id.eq(race).to_numpy()
        cutoff = u3.cutoff_audit(
            built | {"rows": rows.loc[mine]},
            {"samples": int(mine.sum()), "seed": 42, "atol": 1.0e-6},
        )
        same_keys = (
            rows.loc[mine, list(KEY)]
            .reset_index(drop=True)
            .equals(frozen.loc[theirs, list(KEY)].reset_index(drop=True))
        )
        rescored = {}
        for name in {t["model"] for t in triggers}:
            model = record["models"][name]
            kind = model["config"]["input"]
            scores = n1.score_model(model["config"], ROOT / model["model_dir"], frozen_x[kind])
            saved = pd.read_parquet(runs / "historical" / f"{name}.parquet").score.to_numpy()
            rescored[name] = bool(np.array_equal(np.asarray(scores, dtype="float64"), saved))
        report["races"][race] = {
            "rows": int(mine.sum()),
            "labelled_changes": int(rows.loc[mine, "y"].sum()),
            "cutoff_audit": cutoff,
            "keys_equal": bool(same_keys),
            "scaled_inputs_equal": bool(np.array_equal(x[mine], frozen_x["tabular"][theirs])),
            "windows_equal": bool(np.array_equal(windows[mine], frozen_x["sequences"][theirs])),
            "saved_scores_reproduced": rescored,
        }
    report["resources"] = s3._resources(start)
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=n1.CONFIG)
    args = parser.parse_args()
    print(audit(n1.load_config(args.config)))


if __name__ == "__main__":
    main()
