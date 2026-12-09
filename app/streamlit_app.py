"""D1 dashboard: a start page, experiment 1 (all drivers) and experiment 2 (Verstappen).

Reads the precomputed packs demo/exp1/ and demo/exp2/ only; it computes no metric.
User-facing text is Polish; code stays English.
"""

import hashlib
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PAYLOAD = ("rows.parquet", "episodes.parquet", "metrics.json")
SEEDS = [42, 43, 44]
MODELS = {
    "constant": "Stała",
    "logreg": "Regresja logistyczna",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "gru": "GRU",
    "tcn": "TCN",
}
NETWORKS = ["mlp", "gru", "tcn"]
STAGES = {
    "A": "A — wszyscy kierowcy + sytuacja w wyścigu",
    "B": "B — dostrojony do Verstappena",
}
SIDES = {"v1": "Eksp. 1 (v1)", "stage_a": "Eksp. 2, etap A", "stage_b": "Eksp. 2, etap B"}
# One colour set for every chart and for the legend on the start page.
SCORE, THRESHOLD, CHANGE, SAFETY_CAR = "#1f77b4", "#555555", "#d62728", "orange"
TYRE_AGE, STINT_DEG = "#7f7f7f", "#17becf"
WIDTH = 1000  # both panels share one fixed width so their lap axes line up
ALARMS = {
    "timely": ("na czas", "#2ca02c"),
    "late": ("spóźniony", "#8c564b"),
    "early": ("za wcześnie", "#9467bd"),
    "false_alarm": ("fałszywy alarm", "black"),
}
ALARM_SCALE = alt.Scale(
    domain=[label for label, _ in ALARMS.values()],
    range=[colour for _, colour in ALARMS.values()],
)


def demo_dir():
    return Path(os.environ.get("PITSTOP_DEMO_DIR", "demo"))


@st.cache_data
def load_pack(folder):
    """Return (rows, episodes, metrics, metadata); raise if the pack is inconsistent."""
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    for name in PAYLOAD:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if digest != meta["payload_sha256"][name]:
            raise ValueError(f"{name} does not match the hash in metadata.json")
    rows = pd.read_parquet(folder / "rows.parquet")
    episodes = pd.read_parquet(folder / "episodes.parquet")
    metrics = json.loads((folder / "metrics.json").read_text())
    missing = [m for m in meta["models"] if m not in rows.columns]
    if missing:
        raise ValueError(f"no scores for {missing}")
    if sorted(rows.race_id.unique()) != metrics["test"]["races"]:
        raise ValueError("races differ between rows.parquet and metrics.json")
    return rows, episodes, metrics, meta


def open_pack(name):
    """Load one pack, or show a message in the current tab and return None."""
    folder = demo_dir() / name
    try:
        return load_pack(str(folder))
    except FileNotFoundError as err:
        st.info(f"Brak paczki danych: nie znaleziono `{err.filename}` (oczekiwano {folder}/).")
    except (KeyError, ValueError, TypeError) as err:
        st.error(f"Paczka danych {folder}/ jest niespójna: {err}.")
    return None


def race_name(meta):
    return lambda race: meta["event_names"].get(race, race)


# Charts -------------------------------------------------------------------------------------


def make_chart(rows, score, threshold, alerts):
    """Top: score, threshold, changes, SC/VSC and alarms. Bottom: unscaled tyre inputs."""
    rows = rows.assign(score=rows[score], start=rows.target_lap - 0.5, end=rows.target_lap + 0.5)
    laps = alt.Scale(domain=[int(rows.lap_number.min()) - 1, int(rows.target_lap.max()) + 1])
    x = alt.X("target_lap:Q", title="Okrążenie", scale=laps)
    base = alt.Chart(rows)
    bands = (
        base.transform_filter("datum.sc || datum.vsc")
        .mark_rect(opacity=0.25, color=SAFETY_CAR)
        .encode(x=alt.X("start:Q", scale=laps), x2="end:Q")
    )
    changes = (
        base.transform_filter("datum.y == 1")
        .mark_rule(color=CHANGE, strokeWidth=2)
        .encode(x=x, tooltip=[alt.Tooltip("target_lap:Q", title="Zmiana opon na okrążeniu")])
    )
    line = base.mark_line(color=SCORE).encode(
        x=x,
        y=alt.Y("score:Q", title="Wynik modelu", scale=alt.Scale(domain=[0, 1])),
        tooltip=[
            alt.Tooltip("target_lap:Q", title="Okrążenie"),
            alt.Tooltip("score:Q", title="Wynik", format=".3f"),
        ],
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=THRESHOLD, strokeDash=[6, 4])
        .encode(y="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="Próg", format=".3f")])
    )
    alerts = alerts.assign(label=alerts["class"].map(lambda c: ALARMS[c][0]))
    diamonds = (
        alt.Chart(alerts)
        .mark_point(filled=True, size=120, shape="diamond", opacity=1)
        .encode(
            x=alt.X("forecast_lap:Q", scale=laps),
            y="alert_score:Q",
            color=alt.Color("label:N", scale=ALARM_SCALE, title="Alarm"),
            tooltip=[
                alt.Tooltip("label:N", title="Alarm"),
                alt.Tooltip("alert_lap:Q", title="Ogłoszony po okrążeniu"),
                alt.Tooltip("forecast_lap:Q", title="Przewidziane okrążenie"),
                alt.Tooltip("stop_lap:Q", title="Prawdziwa zmiana"),
                alt.Tooltip("offset:Q", title="Przesunięcie (okr.)"),
                alt.Tooltip("alert_score:Q", title="Wynik", format=".3f"),
            ],
        )
    )
    top = alt.layer(bands, changes, line, rule, diamonds).properties(height=300, width=WIDTH)
    # Inputs are drawn at their own lap t; the score they produce is drawn at t+1 above.
    lap = alt.X("lap_number:Q", title="Okrążenie", scale=laps)
    age = base.mark_line(color=TYRE_AGE).encode(
        x=lap,
        y=alt.Y("tyre_age:Q", title="Wiek opon (okr.)", axis=alt.Axis(titleColor=TYRE_AGE)),
        tooltip=[
            alt.Tooltip("lap_number:Q", title="Okrążenie"),
            alt.Tooltip("tyre_age:Q", title="Wiek opon"),
        ],
    )
    deg = base.mark_line(color=STINT_DEG).encode(
        x=lap,
        y=alt.Y("stint_deg:Q", title="stint_deg (s)", axis=alt.Axis(titleColor=STINT_DEG)),
        tooltip=[
            alt.Tooltip("lap_number:Q", title="Okrążenie"),
            alt.Tooltip("stint_deg:Q", title="stint_deg (s)", format=".3f"),
        ],
    )
    bottom = (
        alt.layer(changes, age, deg)
        .resolve_scale(y="independent")
        .properties(height=150, width=WIDTH)
    )
    return alt.vconcat(top, bottom).resolve_scale(x="shared")


def make_heatmap(rows, score, threshold):
    rows = rows.assign(score=rows[score])
    drivers = sorted(rows.driver_number.unique(), key=int)
    base = alt.Chart(rows).encode(
        x=alt.X("target_lap:O", title="Okrążenie"),
        y=alt.Y("driver_number:N", title="Kierowca (numer)", sort=drivers),
        tooltip=[
            alt.Tooltip("driver_number:N", title="Kierowca"),
            alt.Tooltip("target_lap:Q", title="Okrążenie"),
            alt.Tooltip("score:Q", title="Wynik", format=".3f"),
        ],
    )
    cells = base.mark_rect().encode(
        color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 1], scheme="blues"), title="Wynik")
    )
    alarms = base.transform_filter(alt.datum.score >= threshold).mark_point(
        shape="circle", color="black", size=20
    )
    changes = base.transform_filter("datum.y == 1").mark_rect(
        fill=None, stroke=CHANGE, strokeWidth=2
    )
    return (cells + alarms + changes).properties(height=alt.Step(16))


HOW_TO_READ = (
    "Górny panel: wynik obliczony po okrążeniu t dotyczy okrążenia t+1 i jest rysowany przy "
    "t+1. Dolny panel: wiek opon i `stint_deg` znane po okrążeniu t, rysowane przy t; wiek "
    "opon spada na pierwszym okrążeniu na nowych oponach. Legenda: zakładka Start."
)


# Start ----------------------------------------------------------------------------------------


def legend_html():
    def swatch(colour, symbol):
        return f'<span style="color:{colour};font-size:1.2em">{symbol}</span>'

    items = [
        (swatch(SCORE, "━━"), "wynik modelu (0–1) dla każdego okrążenia"),
        (swatch(THRESHOLD, "╌╌"), "zamrożony próg: wynik na progu lub wyżej to alarm"),
        (swatch(CHANGE, "┃"), "prawdziwa zmiana opon"),
        (
            '<span style="background:rgba(255,165,0,0.3)">&nbsp;&nbsp;&nbsp;&nbsp;</span>',
            "okrążenia z samochodem bezpieczeństwa (SC) lub wirtualnym (VSC)",
        ),
    ]
    items += [(swatch(colour, "◆"), f"alarm: {label}") for label, colour in ALARMS.values()]
    items += [
        (swatch(TYRE_AGE, "━━"), "dolny panel: wiek opon w okrążeniach"),
        (swatch(STINT_DEG, "━━"), "dolny panel: `stint_deg`, spadek tempa w stincie (s)"),
    ]
    return "<br>".join(f"{symbol}&nbsp; {text}" for symbol, text in items)


def start_table(metrics):
    """Seed means on Verstappen's test laps, as in reports/experiment2-n2/N2.md."""
    return pd.DataFrame(
        [
            {
                "sieć": MODELS[row["network"]],
                "wariant": SIDES[row["side"]],
                "AP": f"{row['average_precision']:.3f}",
                "F1 (okrążenia)": f"{row['f1']:.3f}",
                "na czas": f"{row['timely_rate']:.3f}",
                "fałszywe alarmy / wyścig": f"{row['false_alarms_per_race']:.2f}",
            }
            for row in metrics["start_table"]
        ]
    )


def start_tab():
    st.markdown(
        "**Co przewidujemy?** Po każdym okrążeniu *t* model dostaje to, co wiadomo na jego "
        "końcu (wiek i mieszanka opon, liczba postojów, tempo, pozycja, odstępy, SC/VSC), i daje "
        "wynik 0–1: jak bardzo "
        "prawdopodobne jest, że kierowca zmieni opony na okrążeniu *t+1*. Wynik powyżej "
        "zamrożonego progu to alarm. Testem są wyścigi sezonu 2025, rundy 13–24 (11 wyścigów), "
        "oceniane jeden raz."
    )
    st.markdown(
        "**Eksperyment 1 — cała stawka (baseline).** Sześć modeli (stała, regresja "
        "logistyczna, LightGBM, MLP, GRU, TCN), każdy z trzema ziarnami losowymi, uczonych na "
        "wszystkich kierowcach z sezonów 2022–2024; progi wybrano na walidacji (2025, rundy 1–12). "
        "Pytanie: czy z danych o okrążeniach da się "
        "przewidzieć zmianę opon u dowolnego kierowcy?"
    )
    st.markdown(
        "**Eksperyment 2 — Verstappen.** Te same sieci (MLP, GRU, TCN) z dodatkowymi danymi o "
        "sytuacji w wyścigu: etap A uczy się na wszystkich kierowcach, etap B dostraja etap A "
        "do okrążeń Maxa Verstappena. Pytanie: czy to poprawia trafienie jego zmian opon na "
        "czas w porównaniu z eksperymentem 1?"
    )
    st.subheader("Legenda wykresów")
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.markdown(
        "Romb stoi na okrążeniu, które alarm przewiduje. Alarm **na czas**: zmiana przyszła "
        "na tym okrążeniu albo na następnym. **Spóźniony**: przewidziane okrążenie wypada "
        "jedno po zmianie. **Za wcześnie**: dwa okrążenia przed zmianą. **Fałszywy alarm**: "
        "w pobliżu nie było zmiany."
    )
    st.subheader("Verstappen: eksperyment 1 a eksperyment 2")
    pack = open_pack("exp2")
    if pack is None:
        return
    _, _, metrics, _ = pack
    test = metrics["test"]
    st.dataframe(start_table(metrics), hide_index=True)
    st.caption(
        f"Okrążenia testowe Verstappena: {len(test['races'])} wyścigów, {test['rows']} "
        f"okrążeń, {test['changes']} zmian opon. Średnie z trzech ziaren, skopiowane z "
        "reports/experiment2-n2/N2.md. AP: średnia precyzja rankingu okrążeń; F1: zgodność "
        "alarmów z okrążeniami zmian; na czas: odsetek zmian trafionych alarmem na czas; "
        "fałszywe alarmy: średnio na wyścig."
    )


# Experiment 1 ---------------------------------------------------------------------------------


def results_table(metrics):
    rows = []
    for record in metrics["runs"].values():
        timing = record["timing"]
        lower, upper = record["average_precision_95"]
        rows.append(
            {
                "model": MODELS[record["model"]],
                "ziarno": record["seed"],
                "AP": f"{record['average_precision']:.3f}",
                "AP 95%": f"{lower:.3f}–{upper:.3f}",
                "F1": f"{record['f1']:.3f}",
                "precyzja": f"{record['precision']:.3f}",
                "czułość": f"{record['recall']:.3f}",
                "na czas": f"{timing['timely']} / {timing['stops']}",
                "fałszywe alarmy / wyścig": f"{timing['false_alarms_per_race']:.2f}",
                "próg": f"{record['threshold']:.3f}",
            }
        )
    order = list(MODELS.values())
    table = pd.DataFrame(rows)
    return table.sort_values(
        ["model", "ziarno"], key=lambda c: c.map(order.index) if c.name == "model" else c
    ).reset_index(drop=True)


def exp1_tab():
    st.markdown(
        "Eksperyment 1: zamrożone modele v1 na wszystkich kierowcach w 11 wyścigach testowych. "
        "Wybierz wyścig, kierowcę, model i ziarno; wykres pokazuje wynik modelu na każdym "
        "okrążeniu i zużycie opon tego kierowcy."
    )
    pack = open_pack("exp1")
    if pack is None:
        return
    rows, episodes, metrics, meta = pack
    left, middle, right, last = st.columns([3, 2, 2, 2])
    race = left.selectbox(
        "Wyścig", metrics["test"]["races"], format_func=race_name(meta), key="exp1_race"
    )
    race_rows = rows[rows.race_id == race]
    driver = middle.selectbox(
        "Kierowca (numer)", sorted(race_rows.driver_number.unique(), key=int), key="exp1_driver"
    )
    model = right.selectbox(
        "Model",
        list(MODELS),
        index=list(MODELS).index("gru"),
        format_func=MODELS.get,
        key="exp1_model",
    )
    seed = last.radio("Ziarno", SEEDS, horizontal=True, key="exp1_seed")
    name = f"{model}_s{seed}"
    record = metrics["runs"].get(name)
    if record is None:
        st.error(f"Paczka danych demo/exp1/ jest niespójna: brak modelu {name}.")
        return
    threshold = record["threshold"]
    driver_rows = race_rows[race_rows.driver_number == driver].sort_values("target_lap")
    alerts = episodes[
        (episodes.model == name)
        & (episodes.race_id == race)
        & (episodes.driver_number == driver)
        & episodes.forecast_lap.notna()
    ]
    if driver_rows.special_tyre_rule.any():
        st.warning("Wyścig ze specjalną zasadą oponową: wzorce zmian mogą odbiegać od innych.")
    st.altair_chart(make_chart(driver_rows, name, threshold, alerts), width="content")
    st.caption(HOW_TO_READ)
    st.subheader("Cała stawka w tym wyścigu")
    st.altair_chart(make_heatmap(race_rows, name, threshold), width="stretch")
    st.caption(
        "Każdy wiersz to kierowca, każda kolumna okrążenie. Kolor to wynik wybranego modelu "
        "(0–1), czarna kropka to alarm (wynik na progu lub wyżej), czerwona ramka to "
        "prawdziwa zmiana opon."
    )
    test = metrics["test"]
    st.subheader("Wyniki wszystkich modeli na teście")
    st.dataframe(results_table(metrics), hide_index=True)
    st.caption(
        f"Test: {len(test['races'])} wyścigów, {test['drivers']} kierowców, {test['rows']} "
        f"okrążeń, {test['changes']} zmian opon. **AP** — średnia precyzja: jak wysoko model "
        f"stawia okrążenia przed zmianą (losowy model ≈ {test['changes'] / test['rows']:.3f}); "
        "**AP 95%** — przedział ufności z bootstrapu po wyścigach; **F1**, **precyzja**, "
        "**czułość** — alarmy (wynik ≥ próg) porównane z okrążeniami zmian; **na czas** — "
        "zmiany trafione alarmem na czas; **fałszywe alarmy / wyścig** — alarmy bez zmiany w "
        "pobliżu, średnio na wyścig; **próg** — zamrożony na walidacji (2025, rundy 1–12). "
        "Wartości z "
        "reports/test-v1.md; alarmy liczy eksporter kodem S2 z zapisanych wyników."
    )


# Experiment 2 ---------------------------------------------------------------------------------


def race_counts(record, race):
    counts = record["races"][race]
    labels = {
        "stops": "zmiany opon",
        "alerts": "alarmy",
        "timely": "na czas",
        "early": "za wcześnie",
        "late": "spóźnione",
        "missed": "przegapione",
        "false_alarms": "fałszywe alarmy",
    }
    return pd.DataFrame([{label: counts[key] for key, label in labels.items()}])


def networks_table(metrics):
    rows = []
    for network in NETWORKS:
        for seed in SEEDS:
            row = {"sieć": MODELS[network], "ziarno": seed}
            for stage in STAGES:
                record = metrics["models"][f"{stage}_{network}_s{seed}"]
                timing = record["timing"]
                row[f"{stage}: AP"] = f"{record['average_precision']:.3f}"
                row[f"{stage}: na czas"] = f"{timing['timely']} / {timing['stops']}"
                row[f"{stage}: fałszywe alarmy / wyścig"] = f"{timing['false_alarms_per_race']:.2f}"
            rows.append(row)
    return pd.DataFrame(rows)


def exp2_tab():
    st.markdown(
        "Eksperyment 2: sieci MLP, GRU i TCN dla Maxa Verstappena (Red Bull) w tych samych 11 "
        "wyścigach testowych. Wybierz wyścig, etap, sieć i ziarno; wykres pokazuje wynik "
        "sieci na każdym okrążeniu i zużycie jego opon."
    )
    pack = open_pack("exp2")
    if pack is None:
        return
    rows, episodes, metrics, meta = pack
    left, middle, right, last = st.columns([3, 3, 2, 2])
    race = left.selectbox(
        "Wyścig", metrics["test"]["races"], format_func=race_name(meta), key="exp2_race"
    )
    stage = middle.radio("Etap", list(STAGES), format_func=STAGES.get, key="exp2_stage")
    network = right.radio("Sieć", NETWORKS, format_func=MODELS.get, key="exp2_network")
    seed = last.radio("Ziarno", SEEDS, horizontal=True, key="exp2_seed")
    name = f"{stage}_{network}_s{seed}"
    record = metrics["models"].get(name)
    if record is None:
        st.error(f"Paczka danych demo/exp2/ jest niespójna: brak modelu {name}.")
        return
    race_rows = rows[rows.race_id == race].sort_values("target_lap")
    alerts = episodes[
        (episodes.model == name) & (episodes.race_id == race) & episodes.forecast_lap.notna()
    ]
    if race_rows.special_tyre_rule.any():
        st.warning("Wyścig ze specjalną zasadą oponową: wzorce zmian mogą odbiegać od innych.")
    st.altair_chart(make_chart(race_rows, name, record["threshold"], alerts), width="content")
    st.caption(HOW_TO_READ)
    st.dataframe(race_counts(record, race), hide_index=True)
    test = metrics["test"]
    comparisons = metrics["comparisons"].values()
    failures = sum(c["outcome"] == "failure" for c in comparisons)
    st.subheader(f"Wszystkie {len(test['races'])} wyścigi testowe")
    st.dataframe(networks_table(metrics), hide_index=True)
    st.caption(
        f"{test['rows']} okrążeń Verstappena, {test['changes']} zmian opon. **AP** — średnia "
        "precyzja; **na czas** — zmiany trafione alarmem na czas; **fałszywe alarmy / "
        "wyścig** — alarmy bez zmiany w pobliżu. Progi zamrożone na walidacji przed testem. "
        f"Reguła U1 (odsetek na czas, 97,5% bootstrap po wyścigach): {failures} z "
        f"{len(comparisons)} porównań to porażka. Wartości z reports/experiment2-n2/N2.md."
    )


def main():
    st.set_page_config(page_title="Zmiany opon w F1", layout="wide")
    st.title("Przewidywanie zmian opon w F1")
    start, exp1, exp2 = st.tabs(
        ["Start", "Eksperyment 1 — cała stawka (baseline)", "Eksperyment 2 — Verstappen"]
    )
    with start:
        start_tab()
    with exp1:
        exp1_tab()
    with exp2:
        exp2_tab()


main()
