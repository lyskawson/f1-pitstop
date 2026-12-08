"""U3 measures: timely rate, its paired race bootstrap, U1 outcome rules and unresolved visits."""

import numpy as np

from pitstop.labels import LABELS
from pitstop.s2_metrics import alert_timing

TIMING_FIELDS = ("timely", "stops", "alerts", "false_alarms")


def race_timing(frame, threshold):
    """Per-race timely, stop, alert and false-alarm counts in sorted race order."""
    _, races = alert_timing(frame, threshold)
    order = sorted(races)
    counts = np.array([[races[key][f] for f in TIMING_FIELDS] for key in order], dtype=np.int64)
    return [race for race, _ in order], counts


def timely_rate(counts):
    """Pooled timely matches / labelled changes; None when no change is labelled."""
    timely, stops = counts[:, 0].sum(), counts[:, 1].sum()
    return float(timely / stops) if stops else None


def _race_draws(n_races, draws, seed):
    return np.random.default_rng(seed).integers(n_races, size=(draws, n_races))


def paired_timely_bootstrap(left, right, left_threshold, right_threshold, *, draws, seed, level):
    """Left minus right timely rate over paired race draws with a percentile interval.

    Both frames must hold identical keys and labels. A draw without labelled changes leaves
    both rates undefined; it is omitted and counted.
    """
    left_races, a = race_timing(left, left_threshold)
    right_races, b = race_timing(right, right_threshold)
    if left_races != right_races or not np.array_equal(a[:, 1], b[:, 1]):
        raise ValueError("Paired timely rates need identical races and labelled changes")
    point_left, point_right = timely_rate(a), timely_rate(b)
    point = None if point_left is None else point_left - point_right
    differences = []
    for draw in _race_draws(len(left_races), draws, seed) if left_races else []:
        stops = a[draw, 1].sum()
        if stops:
            differences.append((a[draw, 0].sum() - b[draw, 0].sum()) / stops)
    tail = (1 - level) / 2 * 100
    bounds = np.percentile(differences, [tail, 100 - tail]).tolist() if differences else None
    return {
        "left_timely_rate": point_left,
        "right_timely_rate": point_right,
        "difference": point,
        "interval": None if bounds is None else {"lower": bounds[0], "upper": bounds[1]},
        "bootstrap": {
            "unit": "race",
            "draws": int(draws),
            "seed": int(seed),
            "level": float(level),
            "method": "percentile",
            "omitted_zero_change_draws": int(draws - len(differences)) if left_races else 0,
            "undefined_handling": "omit_and_count",
        },
    }


def false_alarms_per_race(counts):
    return float(counts[:, 3].sum() / len(counts)) if len(counts) else None


def outcome(paired, candidate_false_alarms, limit, leakage_alarm):
    """Classify one comparison exactly as the U1 table: halt, failure, success or tie."""
    if leakage_alarm:
        return "halt"
    interval = paired["interval"]
    over_limit = candidate_false_alarms is not None and candidate_false_alarms > limit
    if over_limit or (interval is not None and interval["upper"] < 0):
        return "failure"
    if interval is None or candidate_false_alarms is None:
        return "undefined"  # U1 has no rule when every draw lacks a labelled change
    if interval["lower"] > 0:
        return "success"
    return "tie"


def unresolved_visits(evidence, visits, predictions, thresholds):
    """Count D2-unlabelled focal visits, omitted rows, broken alert runs and nearby alerts.

    `evidence` holds the focal build_labels evidence rows of eligible races, `visits` their
    pit_visits rows. A visit is unresolved when its D2 reason has no label. An alert run is
    broken when an alert is emitted at lap e, lap e-1 is an omitted row and lap e-2 alarmed.
    A forecast (emission lap + 1) is near a visit when it lies within two laps of its in-lap.
    """
    unresolved = visits.loc[~visits.reason_code.isin(LABELS)]
    omitted = evidence.loc[evidence.y.isna()]
    result = {
        "visits": len(visits),
        "unresolved_visits": len(unresolved),
        "unresolved_by_reason": unresolved.reason_code.value_counts().sort_index().to_dict(),
        "unconfirmed_visits": int((~visits.confirmed).sum()),
        "omitted_rows": len(omitted),
        "omitted_rows_by_reason": omitted.reason_code.value_counts().sort_index().to_dict(),
        "models": {},
    }
    omitted_laps = {
        pair: set(rows.lap_number) for pair, rows in omitted.groupby(["race_id", "driver_number"])
    }
    visit_laps = {
        pair: set(rows.in_lap) for pair, rows in unresolved.groupby(["race_id", "driver_number"])
    }
    for name, frame in predictions.items():
        _, races = alert_timing(frame, thresholds[name])
        broken = near = 0
        for (race, driver), record in races.items():
            rows = frame.loc[frame.race_id.eq(race) & frame.driver_number.eq(driver)]
            alarmed = set(rows.lap_number[rows.score.ge(thresholds[name])])
            gaps = omitted_laps.get((race, driver), set())
            in_laps = visit_laps.get((race, driver), set())
            for emission in record["emission_laps"]:
                broken += emission - 1 in gaps and emission - 2 in alarmed
                near += any(abs(emission + 1 - lap) <= 2 for lap in in_laps)
        result["models"][name] = {"broken_alert_runs": int(broken), "alerts_near_visit": int(near)}
    return result
