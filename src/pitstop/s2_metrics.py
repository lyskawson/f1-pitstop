"""Evaluate S2 lap alarms, asymmetric events and one-to-one alert episodes."""

from collections import Counter

import pandas as pd

from pitstop.contracts import KEY
from pitstop.metrics import group_metrics, paired_bootstrap

COMPARISONS = {
    "specialization": ("focal_logreg", "all_driver_logreg"),
    "teammate_logreg": ("teammate_logreg", "focal_logreg"),
    "teammate_mlp": ("teammate_mlp", "focal_mlp"),
}


def timing_counts(matches, n_alerts, n_stops, n_races):
    offsets = Counter(match["error"] for match in matches)
    detected = len(matches)
    return {
        "alerts": n_alerts,
        "stops": n_stops,
        "detected": detected,
        "missed": n_stops - detected,
        "false_alarms": n_alerts - detected,
        "false_alarms_per_race": (n_alerts - detected) / n_races if n_races else None,
        "timely": offsets[-1] + offsets[0],
        "early": offsets[-2] + offsets[-1],
        "on_time": offsets[0],
        "late": offsets[1],
        "offset_counts": {str(offset): offsets[offset] for offset in range(-2, 2)},
        "mean_signed_error_laps": sum(offsets.elements()) / detected if detected else None,
        "mean_absolute_error_laps": (
            sum(abs(offset) for offset in offsets.elements()) / detected if detected else None
        ),
    }


def alert_timing(frame, threshold):
    """Emit the first alert in each run, then match the oldest eligible alert to each stop."""
    results = {}
    for (race, driver), rows in frame.sort_values(list(KEY)).groupby(list(KEY[:2]), sort=True):
        forecasts, stops = [], []
        previous_alarm = None
        for lap, label, score in rows[["lap_number", "y", "score"]].itertuples(
            index=False, name=None
        ):
            if label == 1:
                stops.append(lap + 1)
            if score >= threshold:
                if previous_alarm != lap - 1:
                    forecasts.append(lap + 1)
                previous_alarm = lap
            else:
                previous_alarm = None
        matches, missed = [], []
        unused = set(forecasts)
        for stop in stops:
            earliest = next((lap for lap in range(stop - 2, stop + 2) if lap in unused), None)
            if earliest is None:
                missed.append(stop)
                continue
            unused.remove(earliest)
            matches.append({"stop_lap": stop, "forecast_lap": earliest, "error": earliest - stop})
        results[race, driver] = {
            **timing_counts(matches, len(forecasts), len(stops), 1),
            "emission_laps": [lap - 1 for lap in forecasts],
            "matches": matches,
            "missed_stop_laps": missed,
            "unmatched_forecast_laps": sorted(unused),
        }
    aggregate = timing_counts(
        [match for record in results.values() for match in record["matches"]],
        sum(record["alerts"] for record in results.values()),
        sum(record["stops"] for record in results.values()),
        frame.race_id.nunique(),
    )
    return aggregate, results


def _metrics(frame, threshold, bootstrap):
    values, undefined = group_metrics(
        frame, threshold, bootstrap_samples=bootstrap["samples"], seed=bootstrap["seed"]
    )
    values["n_lap_alarms"] = int(frame.score.ge(threshold).sum())
    values["undefined_bootstrap_replicates"] = undefined
    return values


def comparison(predictions, thresholds, bootstrap):
    """Use one identical focal sample universe for each model and every paired comparison."""
    columns = [*KEY, "split", "y", "sc", "vsc", "special_tyre_rule"]
    reference = next(iter(predictions.values()))[columns]
    if reference.duplicated(list(KEY)).any() or not all(
        rows[columns].equals(reference) for rows in predictions.values()
    ):
        raise ValueError("S2 requires identical focal keys, labels and status across models")
    models = {}
    alarms = []
    for name, rows in predictions.items():
        threshold = thresholds[name]
        neutralized = rows.sc | rows.vsc
        groups = {
            "overall": rows,
            "green": rows.loc[~neutralized],
            "sc_vsc": rows.loc[neutralized],
            "special_tyre_rule": rows.loc[rows.special_tyre_rule],
        }
        records = {group: _metrics(data, threshold, bootstrap) for group, data in groups.items()}
        for group, record in records.items():
            if any((record[metric] or 0) > 0.6 for metric in ("average_precision", "f1")):
                alarms.append({"model": name, "group": group})
        aggregate, race_timing = alert_timing(rows, threshold)
        by_race = {}
        for (race, driver), subset in rows.groupby(list(KEY[:2]), sort=True):
            metrics = _metrics(subset, threshold, bootstrap | {"samples": 1})
            for key in ("confidence_intervals", "undefined_bootstrap_replicates"):
                del metrics[key]
            metrics["undefined"] = {
                name: reason
                for name, reason in metrics["undefined"].items()
                if not name.startswith("confidence_intervals.")
            }
            by_race[race] = {"lap_and_event": metrics, "alert_timing": race_timing[race, driver]}
        models[name] = {"groups": records, "alert_timing": aggregate, "races": by_race}

    pairs = {
        label: paired_bootstrap(
            predictions[left],
            predictions[right],
            thresholds[left],
            thresholds[right],
            bootstrap_samples=bootstrap["samples"],
            seed=bootstrap["seed"],
        )
        for label, (left, right) in COMPARISONS.items()
    }
    return {
        "bootstrap": bootstrap | {"unit": "race", "confidence_level": 0.95, "method": "percentile"},
        "models": models,
        "paired": pairs,
        "leakage_audit": {"required": bool(alarms), "triggers": alarms},
    }


def prediction_rows(samples, scores, block):
    """Attach probabilities to the exact frozen focal keys used by the scorer."""
    frame = samples.drop(columns=["row_id", "block"]).reset_index(drop=True)
    scores = pd.Series(scores, dtype="float64")
    if len(frame) != len(scores) or not scores.between(0, 1).all():
        raise ValueError("S2 scorer requires one finite probability per focal key")
    return frame.assign(split=block, score=scores, target_lap=frame.lap_number + 1)
