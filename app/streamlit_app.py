"""D11 views: race, field heatmap, model comparison, and the experiment 2 networks.

Reads precomputed demo packs only (demo/, demo/n1/ and demo/v2/).
"""

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

KEY = ["race_id", "driver_number", "lap_number"]


@st.cache_data
def load_pack(pack_dir):
    """Return (predictions joined with sc/vsc flags, thresholds by run_id)."""
    pack = Path(pack_dir)
    predictions = pd.read_parquet(pack / "predictions.parquet")
    samples = pd.read_parquet(pack / "samples.parquet")[[*KEY, "sc", "vsc"]]
    thresholds = json.loads((pack / "thresholds.json").read_text())
    return predictions.merge(samples, on=KEY, validate="many_to_one"), thresholds


def filter_rows(df, race_id, driver, run_id):
    rows = df[(df.race_id == race_id) & (df.driver_number == driver) & (df.run_id == run_id)]
    return rows.sort_values("target_lap")


def make_chart(rows, threshold):
    base = alt.Chart(rows)
    # Status at lap t is shaded on the target lap, where the score is plotted.
    bands = (
        base.transform_filter("datum.sc || datum.vsc")
        .mark_rect(opacity=0.25, color="orange")
        .encode(x="target_lap:Q", x2="target_lap_end:Q")
        .transform_calculate(target_lap_end="datum.target_lap + 1")
    )
    line = base.mark_line().encode(
        x=alt.X("target_lap:Q", title="Target lap (t+1)"),
        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
    )
    pits = base.transform_filter("datum.y == 1").mark_rule(color="red").encode(x="target_lap:Q")
    rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
        color="green", strokeDash=[6, 4]
    )
    return (bands + line + pits + rule.encode(y="threshold:Q")).properties(height=350)


def by_number(drivers):
    """Driver numbers are strings; order them 1, 4, 10, 44 instead of 1, 10, 4, 44."""
    return sorted(drivers.unique(), key=int)


def make_heatmap(rows, threshold):
    base = alt.Chart(rows).encode(
        x=alt.X("target_lap:O", title="Target lap (t+1)"),
        y=alt.Y("driver_number:N", title="Driver", sort=by_number(rows.driver_number)),
    )
    cells = base.mark_rect().encode(
        color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 1], scheme="blues"), title="Score")
    )
    # Alarm = score >= frozen threshold (dot); real tyre change = red outline.
    alarms = base.transform_filter(alt.datum.score >= threshold).mark_point(
        shape="circle", color="black", size=20
    )
    pits = base.transform_filter("datum.y == 1").mark_rect(
        fill=None, stroke="red", strokeWidth=2, strokeOpacity=1
    )
    return (cells + alarms + pits).properties(height=alt.Step(18))


def comparison_table(metrics):
    """One row per run, copied from the test/overall group of metrics.json."""
    rows = []
    for run_id, record in metrics.items():
        g = record["splits"]["test"]["overall"]
        ci = g["confidence_intervals"]["average_precision"]
        _, model, seed, *_ = run_id.split("_")
        rows.append(
            {
                "run_id": run_id,
                "model": model,
                "seed": seed,
                "ap": g["average_precision"],
                "ap_lower": ci["lower"],
                "ap_upper": ci["upper"],
                "prevalence": g["prevalence"],
                "f1": g["f1"],
                "precision": g["precision"],
                "recall": g["recall"],
                "event_f1_k1": g["events"]["1"]["f1"],
                "false_alarms_per_race_k1": g["events"]["1"]["false_alarms_per_race"],
            }
        )
    return pd.DataFrame(rows)


def make_ap_chart(table):
    points = alt.Chart(table).encode(x=alt.X("model:N", title="Model"))
    ap = points.mark_point(filled=True, size=60).encode(
        y=alt.Y("ap:Q", title="Average precision (test)")
    )
    bars = points.mark_errorbar().encode(y="ap_lower:Q", y2="ap_upper:Q")
    # Prevalence is a property of the test split, identical for all runs.
    ref = (
        alt.Chart(table.head(1)).mark_rule(color="red", strokeDash=[6, 4]).encode(y="prevalence:Q")
    )
    return (bars + ap + ref).properties(height=300)


def race_tab(df, race_id, run_id, threshold):
    race = df[df.race_id == race_id]
    driver = st.selectbox("Driver", by_number(race.driver_number))
    rows = filter_rows(df, race_id, driver, run_id)
    st.altair_chart(make_chart(rows, threshold), width="stretch")
    st.caption(
        "A score at lap t predicts a tyre change on lap t+1, so scores are plotted at "
        "target_lap. Red lines are real tyre changes, orange bands are SC/VSC laps "
        "(status at lap t), the dashed line is the frozen threshold."
    )


def heatmap_tab(df, race_id, run_id, threshold):
    rows = df[(df.race_id == race_id) & (df.run_id == run_id)]
    st.altair_chart(make_heatmap(rows, threshold), width="stretch")
    st.caption(
        "Colour is the score (fixed 0..1 scale) at target_lap. Black dots mark alarms "
        "(score >= frozen threshold); red outlines mark real tyre changes on that lap."
    )


def comparison_tab(pack_dir):
    try:
        table = comparison_table(json.loads((pack_dir / "metrics.json").read_text()))
    except FileNotFoundError:
        st.info("`metrics.json` not found in the demo pack, so there is no comparison.")
        return
    except (KeyError, ValueError, TypeError, AttributeError) as err:
        st.error(f"Inconsistent `metrics.json`: {err!r}.")
        return
    st.dataframe(table.drop(columns="run_id"), hide_index=True)
    st.altair_chart(make_ap_chart(table), width="stretch")
    st.caption(
        "Full test-split metrics (all test races, not only the demo races) of the seed-42 "
        "run of each model; bars are 95% bootstrap CIs and the red line is the prevalence. "
        "Overlapping CIs mean no ranking. The mean over seeds is in reports/test-v1.md."
    )


V2_DEFAULT = ["traffic_logreg", "focal_logreg"]
V2_CLASSES = ["timely", "late", "early", "false_alarm"]
V2_COLOURS = ["#2ca02c", "#ff7f0e", "#9467bd", "black"]
V2_MODEL_COLOURS = ["#1f77b4", "#8c564b", "#17becf", "#7f7f7f"]
V2_LABELS = {
    "traffic_logreg": "Candidate: logistic + traffic",
    "focal_logreg": "Logistic, Verstappen",
    "all_driver_logreg": "Logistic, all drivers",
    "constant": "Constant",
}


@st.cache_data
def load_v2_pack(pack_dir):
    """Return the experiment 2 pack; raise KeyError or ValueError if it is inconsistent."""
    pack = Path(pack_dir)
    predictions = pd.read_parquet(pack / "predictions.parquet")
    episodes = pd.read_parquet(pack / "episodes.parquet")
    thresholds = json.loads((pack / "thresholds.json").read_text())
    metrics = json.loads((pack / "metrics.json").read_text())
    names = json.loads((pack / "metadata.json").read_text())["event_names"]
    models = sorted(predictions.model.unique())
    if sorted(thresholds) != models or sorted(metrics["models"]) != models:
        raise ValueError("models differ between predictions, thresholds and metrics")
    if sorted(predictions.race_id.unique()) != sorted(metrics["eligibility"]["eligible_races"]):
        raise ValueError("races differ between predictions and metrics")
    return predictions, episodes, thresholds, metrics, names


def make_v2_chart(rows, alerts, thresholds):
    """Score per lap for each model, its frozen threshold, real changes and alert classes."""
    labels = alt.Scale(domain=list(V2_LABELS.values()), range=V2_MODEL_COLOURS)
    rows = rows.assign(label=rows.model.map(V2_LABELS))
    status = rows.drop_duplicates("target_lap")
    bands = (
        alt.Chart(status)
        .transform_filter("datum.sc || datum.vsc")
        .transform_calculate(target_lap_end="datum.target_lap + 1")
        .mark_rect(opacity=0.25, color="orange")
        .encode(x="target_lap:Q", x2="target_lap_end:Q")
    )
    pits = (
        alt.Chart(status[status.y == 1])
        .mark_rule(color="red", strokeWidth=2)
        .encode(x="target_lap:Q", tooltip=[alt.Tooltip("target_lap:Q", title="Tyre change")])
    )
    lines = (
        alt.Chart(rows)
        .mark_line()
        .encode(
            x=alt.X("target_lap:Q", title="Target lap (t+1)"),
            y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("label:N", scale=labels, title="Model"),
        )
    )
    limits = pd.DataFrame({"model": list(thresholds), "threshold": list(thresholds.values())})
    limits["label"] = limits.model.map(V2_LABELS)
    rules = (
        alt.Chart(limits[limits.model.isin(rows.model.unique())])
        .mark_rule(strokeDash=[6, 4])
        .encode(y="threshold:Q", color=alt.Color("label:N", scale=labels, legend=None))
    )
    points = (
        alt.Chart(alerts)
        .mark_point(filled=True, size=90, shape="diamond", opacity=1)
        .encode(
            x="forecast_lap:Q",
            y="alert_score:Q",
            color=alt.Color(
                "class:N",
                scale=alt.Scale(domain=V2_CLASSES, range=V2_COLOURS),
                title="Alert",
            ),
            tooltip=[
                "model:N",
                "class:N",
                "alert_lap:Q",
                "forecast_lap:Q",
                "stop_lap:Q",
                "offset:Q",
            ],
        )
    )
    layers = alt.layer(bands, pits, lines, rules, points)
    return layers.resolve_scale(color="independent").properties(height=380)


def v2_race_table(metrics, race_id, models):
    rows = []
    for model in models:
        timing = metrics["models"][model]["races"][race_id]
        rows.append(
            {"model": V2_LABELS.get(model, model)}
            | {k: timing[k] for k in ("stops", "detected", "timely", "late", "false_alarms")}
        )
    return pd.DataFrame(rows)


def v2_summary(metrics):
    """Copied U4 values: the primary measure, both comparisons and secondary AP."""
    stops = metrics["eligibility"]["labelled_changes"]
    rows = []
    for model, record in metrics["models"].items():
        ci = record["average_precision_ci95"]
        rows.append(
            {
                "model": V2_LABELS.get(model, model),
                "threshold": f"{record['threshold']:.3f}",
                "timely": f"{record['alert_timing']['timely']} / {stops}",
                "timely rate": f"{record['timely_rate']:.3f}",
                "false alarms / race": f"{record['false_alarms_per_race']:.2f}",
                "AP [95% CI]": f"{record['average_precision']:.3f} "
                f"[{ci['lower']:.3f}, {ci['upper']:.3f}]",
            }
        )
    order = {label: i for i, label in enumerate(V2_LABELS.values())}
    table = pd.DataFrame(rows).sort_values("model", key=lambda c: c.map(order))
    lines = []
    names = list(V2_LABELS)
    for name, c in sorted(
        metrics["comparisons"].items(), key=lambda item: names.index(item[0].split(" minus ")[1])
    ):
        left, right = (V2_LABELS.get(m, m) for m in name.split(" minus "))
        lines.append(
            f"- {left} minus {right}: {c['difference']:+.3f} "
            f"({c['level']:.1%} interval {c['interval']['lower']:+.3f} to "
            f"{c['interval']['upper']:+.3f}) → **{c['outcome']}**"
        )
    return table, "\n".join(lines)


def v2_tab(pack_dir):
    try:
        predictions, episodes, thresholds, metrics, names = load_v2_pack(pack_dir)
    except FileNotFoundError as err:
        st.info(f"Experiment 2 pack incomplete: `{err.filename}` not found (expected demo/v2/).")
        return
    except (KeyError, ValueError, TypeError) as err:
        st.error(f"Inconsistent experiment 2 pack: {err!r}.")
        return
    eligibility = metrics["eligibility"]
    st.markdown(
        f"Max Verstappen (Red Bull), 2025 rounds 13–24: {len(eligibility['eligible_races'])} "
        f"races, {eligibility['scored_laps']} laps, {eligibility['labelled_changes']} tyre "
        "changes. The single approved test run of experiment 2."
    )
    races = sorted(predictions.race_id.unique())
    race_id = st.selectbox(
        "Race (exp. 2)", races, format_func=lambda r: names.get(r, r), key="v2_race"
    )
    models = sorted(predictions.model.unique(), key=list(V2_LABELS).index)
    chosen = st.multiselect(
        "Models",
        models,
        default=[m for m in V2_DEFAULT if m in models],
        format_func=lambda m: V2_LABELS.get(m, m),
        key="v2_models",
    )
    race = predictions[predictions.race_id == race_id]
    rows = race[race.model.isin(chosen)]
    if race.special_tyre_rule.any():
        st.warning(
            "Special tyre rule race: tyre-change patterns may differ from other races, "
            "so U4 also reports it as a separate group."
        )
    if not chosen:
        st.info("Select at least one model.")
    else:
        rows = rows.sort_values(["model", "target_lap"])
        alerts = episodes[
            (episodes.race_id == race_id)
            & episodes.model.isin(chosen)
            & episodes.forecast_lap.notna()
        ]
        chosen_thresholds = {m: thresholds[m] for m in chosen}
        st.altair_chart(make_v2_chart(rows, alerts, chosen_thresholds), width="stretch")
        st.caption(
            "Scores are plotted at the target lap they predict. Red lines are real tyre "
            "changes, orange bands are SC/VSC laps (status at lap t), dashed lines are each "
            "model's frozen threshold. Diamonds mark the forecast lap of each alert episode: "
            "timely "
            "(the change comes on that lap or the next), late (one lap after the change), "
            "early (two laps before) or false alarm (black)."
        )
        st.dataframe(v2_race_table(metrics, race_id, chosen), hide_index=True)
    table, comparisons = v2_summary(metrics)
    st.subheader("Test result (all 11 races)")
    st.dataframe(table, hide_index=True)
    st.markdown(comparisons)
    st.caption(
        "Values copied from reports/single-driver-v2/U4-test.json; the app computes no "
        "metric. A tie means no measurable difference in the timely rate, not proof of "
        "no effect. Thresholds were frozen on 2024 data. This is the one approved test "
        "run of experiment 2 and it will not be repeated. Residual risk (U4): the team "
        "had seen the v1 test results on these same races before experiment 2 was "
        "designed, so this block is unseen for experiment 2 models but not for the team."
    )


N1_NETWORKS = {"mlp": "MLP", "gru": "GRU", "tcn": "TCN"}
N1_SEEDS = [42, 43, 44]
ALERT_LEGEND = alt.Scale(domain=V2_CLASSES, range=V2_COLOURS)


def make_n1_chart(rows, alerts, threshold):
    """One network's score per lap, its frozen threshold, real changes, SC/VSC and alerts."""
    base = alt.Chart(rows)
    bands = (
        base.transform_filter("datum.sc || datum.vsc")
        .transform_calculate(target_lap_end="datum.target_lap + 1")
        .mark_rect(opacity=0.25, color="orange")
        .encode(x="target_lap:Q", x2="target_lap_end:Q")
    )
    pits = (
        base.transform_filter("datum.y == 1")
        .mark_rule(color="red", strokeWidth=2)
        .encode(x="target_lap:Q", tooltip=[alt.Tooltip("target_lap:Q", title="Tyre change")])
    )
    line = base.mark_line().encode(
        x=alt.X("target_lap:Q", title="Lap being predicted (t+1)"),
        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
        tooltip=["target_lap:Q", alt.Tooltip("score:Q", format=".3f")],
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="green", strokeDash=[6, 4])
        .encode(y="threshold:Q")
    )
    points = (
        alt.Chart(alerts)
        .mark_point(filled=True, size=110, shape="diamond", opacity=1)
        .encode(
            x="forecast_lap:Q",
            y="alert_score:Q",
            color=alt.Color("class:N", scale=ALERT_LEGEND, title="Alarm"),
            tooltip=["class:N", "alert_lap:Q", "forecast_lap:Q", "stop_lap:Q", "offset:Q"],
        )
    )
    return alt.layer(bands, pits, line, rule, points).properties(height=380)


def n1_summary(metrics):
    """Per network and seed over all test races, copied from the pack."""
    stops = metrics["eligibility"]["labelled_changes"]
    rows = []
    for model, record in metrics["models"].items():
        family, _, seed = model.partition("_s")
        timing = record["alert_timing"]
        rows.append(
            {
                "network": N1_NETWORKS[family],
                "seed": int(seed),
                "on time": f"{timing['timely']} / {stops}",
                "detected": f"{timing['detected']} / {stops}",
                "false alarms": timing["false_alarms"],
                "false alarms / race": f"{record['false_alarms_per_race']:.2f}",
                "AP": f"{record['average_precision']:.3f}",
            }
        )
    order = list(N1_NETWORKS.values())
    return pd.DataFrame(rows).sort_values(
        ["network", "seed"], key=lambda c: c.map(order.index) if c.name == "network" else c
    )


def n1_tab(pack_dir):
    try:
        predictions, episodes, thresholds, metrics, names = load_v2_pack(pack_dir)
    except FileNotFoundError as err:
        st.info(f"Networks pack incomplete: `{err.filename}` not found (expected demo/n1/).")
        return
    except (KeyError, ValueError, TypeError) as err:
        st.error(f"Inconsistent networks pack: {err!r}.")
        return
    eligibility = metrics["eligibility"]
    st.markdown(
        "**Experiment 2: neural networks for Max Verstappen.** MLP, GRU and TCN were trained "
        "only on Verstappen's laps (2022–2023), with the experiment 1 inputs plus the race "
        "situation around him (positions gained or lost, rivals close to him pitting). "
        f"Shown here on the test races of 2025: {len(eligibility['eligible_races'])} races, "
        f"{eligibility['scored_laps']} laps, {eligibility['labelled_changes']} tyre changes."
    )
    left, middle, right = st.columns([3, 2, 2])
    race_id = left.selectbox(
        "Race",
        sorted(predictions.race_id.unique()),
        format_func=lambda r: names.get(r, r),
        key="n1_race",
    )
    family = middle.radio(
        "Network",
        list(N1_NETWORKS),
        format_func=N1_NETWORKS.get,
        horizontal=True,
        key="n1_network",
    )
    seed = right.radio("Seed", N1_SEEDS, horizontal=True, key="n1_seed")
    model = f"{family}_s{seed}"
    rows = predictions[(predictions.race_id == race_id) & (predictions.model == model)]
    rows = rows.sort_values("target_lap")
    alerts = episodes[
        (episodes.race_id == race_id) & (episodes.model == model) & episodes.forecast_lap.notna()
    ]
    if rows.special_tyre_rule.any():
        st.warning("Special tyre rule race: tyre-change patterns may differ from other races.")
    st.altair_chart(make_n1_chart(rows, alerts, thresholds[model]), width="stretch")
    st.caption(
        "How to read it: after each lap t the network gives a score (0–1) that Verstappen "
        "changes tyres on lap t+1; the line is drawn at lap t+1. When the line crosses the "
        "dashed green threshold the network raises an alarm (diamond). Red lines are his real "
        "tyre changes, orange bands are Safety Car / Virtual Safety Car laps. Diamond colour: "
        "timely = the change came on the predicted lap or the next one; late = one lap after "
        "the change; early = two laps before; false alarm = no change nearby."
    )
    timing = metrics["models"][model]["races"][race_id]
    st.dataframe(
        pd.DataFrame(
            [{k: timing[k] for k in ("stops", "timely", "early", "late", "missed", "false_alarms")}]
        ),
        hide_index=True,
    )
    st.subheader(f"All {len(eligibility['eligible_races'])} test races")
    st.dataframe(n1_summary(metrics), hide_index=True)
    st.caption(
        "Values copied from reports/single-driver-v2/N1-test.json; the app computes no metric. "
        "Thresholds were frozen on 2024. The comparison with experiment 1 is in "
        "reports/single-driver-v2/N1.md."
    )


def verstappen_tab(pack_dir):
    n1_tab(pack_dir / "n1")
    with st.expander("Earlier experiment 2 run: logistic models only (U4, superseded)"):
        v2_tab(pack_dir / "v2")


def main():
    st.title("Pit stop dashboard")
    pack_dir = Path(os.environ.get("PITSTOP_DEMO_DIR", "demo"))
    try:
        df, thresholds = load_pack(pack_dir)
    except FileNotFoundError as err:
        st.info(
            f"Demo pack incomplete: `{err.filename}` not found. Set PITSTOP_DEMO_DIR or add demo/."
        )
        return
    except KeyError as err:
        st.error(f"Inconsistent demo pack: missing {err}.")
        return
    try:
        names = json.loads((pack_dir / "metadata.json").read_text())["event_names"]
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        names = {}  # fall back to race_id
    race_id = st.selectbox(
        "Race", sorted(df.race_id.unique()), format_func=lambda r: names.get(r, r)
    )
    run_id = st.selectbox("Model (run_id)", sorted(df[df.race_id == race_id].run_id.unique()))
    st.caption(
        "Race and model above apply to the experiment 1 tabs; the Verstappen tab has its own."
    )
    race_t, heat_t, comp_t, v2_t = st.tabs(
        ["Race view", "Field heatmap", "Model comparison", "Verstappen (exp. 2)"]
    )
    with comp_t:
        comparison_tab(pack_dir)
    with v2_t:
        verstappen_tab(pack_dir)
    if run_id not in thresholds:
        for tab in (race_t, heat_t):
            tab.error(f"Inconsistent demo pack: no threshold for run_id {run_id}.")
        return
    threshold = thresholds[run_id]["threshold"]
    with race_t:
        race_tab(df, race_id, run_id, threshold)
    with heat_t:
        heatmap_tab(df, race_id, run_id, threshold)


main()
