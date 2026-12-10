"""D1/D2 dashboard: start page, experiment 1, experiment 2, the paper comparison (R1) and
the race replay (T13c).

Reads the precomputed packs demo/exp1/, demo/exp2/, demo/r1/ and demo/replay/ only; it
computes no metric.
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


def open_pack(name, loader=load_pack):
    """Load one pack, or show a message in the current tab and return None."""
    folder = demo_dir() / name
    try:
        return loader(str(folder))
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


# Paper comparison (R1) -----------------------------------------------------------------------

R1_PAYLOAD = ("rows.parquet", "metrics.json")
R1_ARMS = {
    "R0": "nasz cel: zmiana opon na okrążeniu t+1 (zamrożony GRU z eksperymentu 1)",
    "R1": "cel artykułu: czy okrążenie t jest zjazdowe (ten sam GRU, uczony od nowa)",
    "R1L": "R1 + surowy czas okrążenia t i jego zmiana od okrążenia t−1",
    "R2": "R1 + uczenie z artykułu: losowa walidacja, SMOTE, wagi klas 1:3",
    "R3": "R2 + sieć z artykułu: Bi-LSTM 256-128-64 na oknie 10 okrążeń",
    "R3L": "R3 + surowy czas okrążenia t i jego zmiana",
    "R4": "R3L + losowy test: 20% okien ze wszystkich wyścigów 2022–2025",
}
R1_STEPS = {
    ("R0", "R1"): "cel artykułu",
    ("R1", "R1L"): "surowy czas okrążenia (GRU)",
    ("R1", "R2"): "losowa walidacja, SMOTE, wagi 1:3",
    ("R2", "R3"): "sieć Bi-LSTM",
    ("R3", "R3L"): "surowy czas okrążenia (Bi-LSTM)",
    ("R3L", "R4"): "losowy test z wyścigów uczących",
}
HIT, MISS = "#2ca02c", "black"
POSITION, LAP_TIME = "#7f7f7f", "#17becf"


@st.cache_data
def load_r1_pack(folder):
    """Return (rows, metrics, metadata) of demo/r1/; raise if the pack is inconsistent."""
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    for name in R1_PAYLOAD:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if digest != meta["payload_sha256"][name]:
            raise ValueError(f"{name} does not match the hash in metadata.json")
    rows = pd.read_parquet(folder / "rows.parquet")
    metrics = json.loads((folder / "metrics.json").read_text())
    missing = [m for m in meta["models"] if m not in rows.columns]
    if missing:
        raise ValueError(f"no scores for {missing}")
    if sorted(rows.race_id.unique()) != metrics["test"]["races"]:
        raise ValueError("races differ between rows.parquet and metrics.json")
    return rows, metrics, meta


def r1_results_table(metrics):
    rows = []
    for arm, label in R1_ARMS.items():
        record = metrics["arms"][arm]
        means = record["seed_means"]
        rows.append(
            {
                "ramię": arm,
                "co dodaje": label,
                "wiersze testowe": record["rows"],
                "zjazdy": record["positives"],
                "wyścigi": record["races"],
                "precyzja": f"{means['precision']:.3f}",
                "czułość": f"{means['recall']:.3f}",
                "F1": f"{means['f1']:.3f}",
                "AUC-PR": f"{means['auc_pr']:.3f}",
            }
        )
    return pd.DataFrame(rows)


def r1_steps_table(metrics):
    return pd.DataFrame(
        [
            {
                "krok": f"{step['from']} → {step['to']}",
                "dodany element": R1_STEPS[step["from"], step["to"]],
                "zmiana F1": f"{step['f1_change']:+.3f}",
                "zmiana AUC-PR": f"{step['auc_pr_change']:+.3f}",
            }
            for step in metrics["steps"]
        ]
    )


def make_r1_bars(metrics):
    data = pd.DataFrame(
        [
            {"ramię": arm, "miara": label, "wartość": metrics["arms"][arm]["seed_means"][key]}
            for arm in R1_ARMS
            for key, label in (("f1", "F1"), ("auc_pr", "AUC-PR"))
        ]
    )
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("ramię:N", sort=list(R1_ARMS), title="Ramię", axis=alt.Axis(labelAngle=0)),
            xOffset="miara:N",
            y=alt.Y("wartość:Q", scale=alt.Scale(domain=[0, 1]), title="Średnia z 3 ziaren"),
            color=alt.Color("miara:N", scale=alt.Scale(range=[SCORE, "#ff7f0e"]), title=None),
            tooltip=["ramię:N", "miara:N", alt.Tooltip("wartość:Q", format=".3f")],
        )
        .properties(height=260)
    )


def make_r1_chart(rows, arm, name, threshold):
    """Top: score on the lap it refers to, threshold, in-laps, SC/VSC, alarms.

    Bottom: the driver's position and raw lap time at the same lap.
    """
    shift = 1 if arm == "R0" else 0  # R0 predicts lap t+1; the paper arms classify lap t
    in_laps = set(rows.loc[rows.y_next == 1, "lap_number"] + 1)
    rows = rows.assign(
        lap=rows.lap_number + shift,
        score=rows[name],
        start=rows.lap_number - 0.5,
        end=rows.lap_number + 0.5,
    )
    laps = alt.Scale(domain=[int(rows.lap_number.min()) - 1, int(rows.lap_number.max()) + 2])
    base = alt.Chart(rows)
    bands = (
        base.transform_filter("datum.sc || datum.vsc")
        .mark_rect(opacity=0.25, color=SAFETY_CAR)
        .encode(x=alt.X("start:Q", scale=laps), x2="end:Q")
    )
    changes = (
        alt.Chart(pd.DataFrame({"lap": sorted(in_laps)}))
        .mark_rule(color=CHANGE, strokeWidth=2)
        .encode(
            x=alt.X("lap:Q", scale=laps),
            tooltip=[alt.Tooltip("lap:Q", title="Okrążenie zjazdowe")],
        )
    )
    scored = rows.dropna(subset=["score"])
    line = (
        alt.Chart(scored)
        .mark_line(color=SCORE)
        .encode(
            x=alt.X("lap:Q", title="Okrążenie", scale=laps),
            y=alt.Y("score:Q", title="Wynik modelu", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("lap:Q", title="Okrążenie"),
                alt.Tooltip("score:Q", title="Wynik", format=".3f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=THRESHOLD, strokeDash=[6, 4])
        .encode(y="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="Próg", format=".3f")])
    )
    alarms = scored[scored.score >= threshold]
    alarms = alarms.assign(
        label=alarms.lap.map(
            lambda lap: "na okrążeniu zjazdowym" if lap in in_laps else "na innym okrążeniu"
        )
    )
    diamonds = (
        alt.Chart(alarms)
        .mark_point(filled=True, size=120, shape="diamond", opacity=1)
        .encode(
            x=alt.X("lap:Q", scale=laps),
            y="score:Q",
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=["na okrążeniu zjazdowym", "na innym okrążeniu"], range=[HIT, MISS]
                ),
                title="Alarm",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Alarm"),
                alt.Tooltip("lap:Q", title="Okrążenie"),
                alt.Tooltip("score:Q", title="Wynik", format=".3f"),
            ],
        )
    )
    top = alt.layer(bands, changes, line, rule, diamonds).properties(height=300, width=WIDTH)
    lap = alt.X("lap_number:Q", title="Okrążenie", scale=laps)
    position = base.mark_line(color=POSITION).encode(
        x=lap,
        y=alt.Y(
            "position:Q",
            title="Pozycja",
            scale=alt.Scale(reverse=True, zero=False),
            axis=alt.Axis(titleColor=POSITION, format="d", tickMinStep=1),
        ),
        tooltip=[
            alt.Tooltip("lap_number:Q", title="Okrążenie"),
            alt.Tooltip("position:Q", title="Pozycja"),
        ],
    )
    lap_time = base.mark_line(color=LAP_TIME).encode(
        x=lap,
        y=alt.Y(
            "lap_time_s:Q",
            title="Czas okrążenia (s)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(titleColor=LAP_TIME),
        ),
        tooltip=[
            alt.Tooltip("lap_number:Q", title="Okrążenie"),
            alt.Tooltip("lap_time_s:Q", title="Czas okrążenia (s)", format=".3f"),
        ],
    )
    bottom = (
        alt.layer(changes, position, lap_time)
        .resolve_scale(y="independent")
        .properties(height=150, width=WIDTH)
    )
    return alt.vconcat(top, bottom).resolve_scale(x="shared")


def paper_tab():
    pack = open_pack("r1", load_r1_pack)
    if pack is None:
        return
    rows, metrics, meta = pack
    arms = metrics["arms"]
    r0, r1, r1l = (
        f"{arms[a]['seed_means']['f1']:.2f}".replace(".", ",") for a in ("R0", "R1", "R1L")
    )
    st.markdown(
        "**Artykuł.** Sasikumar i in. (2025) uczyli sieć Bi-LSTM na danych FastF1 i podają "
        "dla okrążeń zjazdowych F1 0,81 i AUC-PR 0,88. Ich pytanie brzmi: *czy okrążenie t "
        "jest okrążeniem zjazdowym?*, a wejścia pochodzą z tego samego okrążenia t."
    )
    st.markdown(
        "**Co zrobiliśmy.** Na naszym podziale (uczenie 2022–2024, test: 2025, rundy 13–24, "
        "oceniony jeden raz) dodawaliśmy elementy ich protokołu po jednym. "
        f"**Wniosek:** sama zmiana pytania podnosi F1 tej samej sieci GRU z {r0} do "
        f"{r1}, a surowy czas okrążenia do {r1l}. Na okrążeniu zjazdowym zjazd już "
        "widać w danych (utracone pozycje w alei, wolne okrążenie). Różnicę tworzy pytanie, "
        "a nie słabsze sieci."
    )
    st.subheader("Wyniki na teście")
    st.dataframe(r1_results_table(metrics), hide_index=True)
    st.caption(
        "**ramię** — wariant protokołu; **co dodaje** — element dodany do poprzedniego "
        "ramienia; **wiersze testowe** — okrążenia ocenione na teście; **zjazdy** — okrążenia "
        "dodatnie (R0: zmiana opon na następnym okrążeniu, pozostałe: okrążenie zjazdowe); "
        "**wyścigi** — liczba wyścigów testowych; **precyzja** — jaka część alarmów trafia; "
        "**czułość** — jaka część dodatnich okrążeń ma alarm; **F1** — średnia harmoniczna "
        "precyzji i czułości przy zamrożonym progu; **AUC-PR** — pole pod krzywą "
        "precyzja–czułość, niezależne od progu. Średnie z ziaren 42–44, skopiowane z "
        "reports/paper-replication/R1-test.json (równe R1.md). R4 ma inne wiersze testowe: "
        f"losowe okna z {arms['R4']['races']} wyścigów lat 2022–2025, z tych samych wyścigów co "
        "uczenie, więc nie jest porównywalne z resztą."
    )
    st.subheader("Zmiana po dodaniu jednego elementu")
    st.dataframe(r1_steps_table(metrics), hide_index=True)
    st.caption(
        "**krok** — z którego ramienia do którego; **dodany element** — jedyna różnica między "
        "nimi; **zmiana F1** i **zmiana AUC-PR** — różnica średnich z trzech ziaren."
    )
    st.altair_chart(make_r1_bars(metrics), width="stretch")
    st.subheader("Jeden wyścig")
    left, middle, right, last = st.columns([3, 2, 2, 2])
    race = left.selectbox(
        "Wyścig", metrics["test"]["races"], format_func=race_name(meta), key="r1_race"
    )
    race_rows = rows[rows.race_id == race]
    driver = middle.selectbox(
        "Kierowca (numer)", sorted(race_rows.driver_number.unique(), key=int), key="r1_driver"
    )
    arm = right.selectbox(
        "Ramię",
        meta["arms"],
        index=meta["arms"].index("R1"),
        format_func=lambda a: f"{a} — {R1_ARMS[a]}",
        key="r1_arm",
    )
    seed = last.radio("Ziarno", SEEDS, horizontal=True, key="r1_seed")
    name = f"{arm}_s{seed}"
    threshold = metrics["thresholds"].get(name)
    if threshold is None:
        st.error(f"Paczka danych demo/r1/ jest niespójna: brak progu {name}.")
        return
    driver_rows = race_rows[race_rows.driver_number == driver].sort_values("lap_number")
    st.altair_chart(make_r1_chart(driver_rows, arm, name, threshold), width="content")
    if arm == "R0":
        when = (
            "R0: wynik dla okrążenia zjazdowego jest znany okrążenie wcześniej, po końcu "
            "okrążenia t, zanim kierowca zjedzie."
        )
    else:
        when = (
            f"{arm}: wynik dla okrążenia zjazdowego jest liczony po jego końcu, gdy zjazd już "
            "się odbył i widać go w pozycji i czasie okrążenia."
        )
    st.caption(
        f"{when} Górny panel: wynik na okrążeniu, którego dotyczy, zamrożony próg (przerywana "
        "linia), czerwone linie to prawdziwe okrążenia zjazdowe, pomarańczowe pasy to SC/VSC; "
        "romb to alarm (wynik na progu lub wyżej): zielony na okrążeniu zjazdowym, czarny na "
        "innym. Dolny panel: pozycja (szara, 1 na górze) i surowy czas okrążenia w sekundach "
        "(turkusowy)."
    )


# Race replay ----------------------------------------------------------------------------------

PLAYER = Path(__file__).with_name("replay_player.html")
FOCUS = "max-verstappen"
TEAM_COLOURS = {  # a small fixed palette; teammates share a colour and differ by label
    "red-bull": "#1e3d8f",
    "ferrari": "#dc0000",
    "mercedes": "#00a19c",
    "mclaren": "#ff8000",
    "aston-martin": "#006f62",
    "alpine": "#ff7eb9",
    "williams": "#3a8dde",
    "racing-bulls": "#6c98ff",
    "sauber": "#2fbf2f",
    "haas": "#9a9a9a",
}


@st.cache_data
def load_replay_pack(folder):
    """Return (laps, circuits, metadata) of demo/replay/; raise if the pack is inconsistent."""
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    for name in ("laps.parquet", "circuits.json"):
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if digest != meta["payload_sha256"][name]:
            raise ValueError(f"{name} does not match the hash in metadata.json")
    laps = pd.read_parquet(folder / "laps.parquet")
    circuits = json.loads((folder / "circuits.json").read_text())
    if sorted(laps.race_id.unique()) != meta["races"]:
        raise ValueError("races differ between laps.parquet and metadata.json")
    if sorted(circuits) != meta["races"]:
        raise ValueError("races differ between circuits.json and metadata.json")
    return laps, circuits, meta


def race_winner(laps):
    """(driver number, laps, finish time) of the car with most laps, first to finish them."""
    finish = laps.groupby("driver_number").agg(n=("lap_number", "max"), end=("time_s", "max"))
    winner = finish.sort_values(["n", "end"], ascending=[False, True]).iloc[[0]]
    return winner.index[0], int(winner.n.iloc[0]), float(winner.end.iloc[0])


def neutral_periods(laps, start, winner):
    """SC/VSC laps of the race winner, with their race times (TrackStatus 4 = SC, 6/7 = VSC)."""
    periods = []
    for lap in laps[laps.driver_number == winner].itertuples():
        status = lap.track_status if isinstance(lap.track_status, str) else ""
        kind = "SC" if "4" in status else "VSC" if "6" in status or "7" in status else None
        if kind:
            periods.append(
                {
                    "lap": int(lap.lap_number),
                    "kind": kind,
                    "from": round(lap.lap_start_s - start, 3),
                    "to": round(lap.time_s - start, 3),
                }
            )
    return periods


def focus_data(focus_laps, rows, alerts, threshold, start, race_end):
    """Verstappen's scores, changes and alarm classes, each with the race time it is shown.

    A score for lap t+1 is shown when his lap t ends. A change is shown at his pit entry on
    the change lap (or that lap's end). An alarm's class is shown after the change it matched
    (false alarms at the end of the race); a missed change after the lap a late alarm could
    still have named it.
    """
    ends = (focus_laps.set_index("lap_number").time_s - start).to_dict()
    pit_in = (focus_laps.set_index("lap_number").pit_in_s - start).to_dict()

    def lap_end(lap):
        return ends.get(int(lap), race_end)

    def change_time(lap):
        entry = pit_in.get(int(lap))
        return lap_end(lap) if entry is None or pd.isna(entry) else entry

    scores = [
        {"t": lap_end(r.lap_number), "lap": int(r.target_lap), "score": round(float(r.score), 4)}
        for r in rows.itertuples()
        if int(r.lap_number) in ends
    ]
    changes = [{"t": change_time(lap), "lap": int(lap)} for lap in rows.target_lap[rows.y == 1]]
    alarms, missed = [], []
    for a in alerts.rename(columns={"class": "kind"}).itertuples():
        if a.kind == "missed":
            missed.append({"lap": int(a.stop_lap), "reveal": lap_end(a.stop_lap)})
            continue
        label, colour = ALARMS[a.kind]
        shown = lap_end(a.alert_lap)
        reveal = race_end if pd.isna(a.stop_lap) else max(shown, change_time(a.stop_lap))
        alarms.append(
            {
                "t": shown,
                "lap": int(a.forecast_lap),
                "score": round(float(a.alert_score), 4),
                "label": label,
                "colour": colour,
                "reveal": reveal,
            }
        )
    return {
        "threshold": threshold,
        "scores": scores,
        "changes": changes,
        "alarms": alarms,
        "missed": missed,
    }


def replay_data(laps, start, rows, alerts, threshold, title):
    """Everything the player draws for one race and one model, times relative to the start."""
    winner, total, finish = race_winner(laps)
    periods = neutral_periods(laps, start, winner)
    race_end = round(float(laps.time_s.max()) - start, 3)
    cars = []
    for driver, group in laps.groupby("driver_number", sort=False):
        group = group.sort_values("lap_number")
        first = group.iloc[0]
        pits = group.dropna(subset=["pit_lane_from_s", "pit_lane_to_s"])
        pits = pits[["pit_lane_from_s", "pit_lane_to_s"]] - start
        cars.append(
            {
                "number": driver,
                "label": first.label,
                "colour": TEAM_COLOURS.get(first.team_id, "#999999"),
                "focus": first.driver_id == FOCUS,
                "ends": (group.time_s - start).round(3).tolist(),
                "pits": pits.round(3).values.tolist(),
                # Lapped finishers end after the winner; a car that stops earlier retired.
                "retired": bool(group.time_s.max() < finish),
            }
        )
    focus_laps = laps[laps.driver_id == FOCUS]
    focus = focus_data(focus_laps, rows, alerts, threshold, start, race_end)
    focus["title"] = title
    first_lap = int(rows.lap_number.min()) if len(rows) else 1
    return {
        "end": race_end,
        "laps": total,
        "cars": cars,
        "neutral": periods,
        "focus": focus,
        "lap_domain": [first_lap, max(total, int(rows.target_lap.max()) if len(rows) else total)],
    }


def player_html(data):
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False).replace("</", "<\\/")
    return PLAYER.read_text().replace("__DATA__", payload)


def replay_tab():
    st.markdown(
        "Odtworzenie jednego z 11 wyścigów testowych: każdy samochód to kropka na konturze "
        "prawdziwego toru, a obok pojawiają się prognozy sieci z eksperymentu 2 dla Maxa "
        "Verstappena — dopiero wtedy, gdy byłyby znane, czyli po końcu jego okrążenia *t*."
    )
    replay = open_pack("replay", load_replay_pack)
    if replay is None:
        return
    pack = open_pack("exp2")
    if pack is None:
        return
    laps, circuits, replay_meta = replay
    rows, episodes, metrics, meta = pack
    left, middle, right, last = st.columns([3, 3, 2, 2])
    race = left.selectbox(
        "Wyścig", replay_meta["races"], format_func=race_name(replay_meta), key="replay_race"
    )
    stage = middle.radio("Etap", list(STAGES), format_func=STAGES.get, key="replay_stage")
    network = right.radio("Sieć", NETWORKS, format_func=MODELS.get, key="replay_network")
    seed = last.radio("Ziarno", SEEDS, horizontal=True, key="replay_seed")
    name = f"{stage}_{network}_s{seed}"
    record = metrics["models"].get(name)
    race_laps = laps[laps.race_id == race]
    if record is None or race not in metrics["test"]["races"]:
        st.error(f"Paczki demo/replay/ i demo/exp2/ nie pasują do siebie: {race}, {name}.")
        return
    focus = race_laps.loc[race_laps.driver_id == FOCUS, "driver_number"].unique()
    race_rows = rows[rows.race_id == race].sort_values("lap_number")
    if list(focus) != list(race_rows.driver_number.unique()):
        st.error("Paczki demo/replay/ i demo/exp2/ różnią się numerem Verstappena.")
        return
    alerts = episodes[(episodes.model == name) & (episodes.race_id == race)]
    title = f"Verstappen — {MODELS[network]}, etap {stage}, ziarno {seed}"
    data = replay_data(
        race_laps,
        replay_meta["race_start_s"][race],
        race_rows.assign(score=race_rows[name]),
        alerts,
        record["threshold"],
        title,
    )
    data["track"] = circuits[race]
    st.iframe(player_html(data), height=560)
    st.caption(
        "Tor to prawdziwy kontur (bacinger/f1-circuits, licencja MIT), obrócony tak, by "
        "zmieścił się w ramce. Pozycje są interpolowane liniowo z czasów końca okrążeń "
        "(FastF1), a nie z telemetrii: kropka jedzie wzdłuż okrążenia ze stałą prędkością, więc "
        "jej miejsce na torze może odbiegać od rzeczywistego (np. w zakrętach), ale kolejność i "
        "odstępy wynikają z czasów okrążeń. Aleja serwisowa to schematyczny odcinek obok prostej "
        "start/meta; samochód stoi na nim między czasem wjazdu i wyjazdu. Po ostatnim zapisanym "
        "okrążeniu samochód znika (meta lub DNF). Kolor kropki to zespół, czarna obwódka to "
        "Verstappen."
    )
    st.caption(
        "Wykres obok: wynik sieci dla okrążenia t+1 pojawia się dopiero po końcu okrążenia t "
        "Verstappena; przerywana linia to zamrożony próg, czerwona plakietka — wynik na progu "
        "lub wyżej. Czerwona linia: prawdziwa zmiana opon, pokazana w chwili wjazdu do alei. "
        "Romb to alarm; jego klasa (na czas, spóźniony, za wcześnie, fałszywy alarm, "
        "przegapiony) pojawia się dopiero po zmianie albo po końcu wyścigu. Pomarańczowe pasy: "
        "SC (ciemniejsze) i VSC z TrackStatus zwycięzcy. Nic nie jest tu liczone ani oceniane "
        "na nowo: wyniki i progi pochodzą z demo/exp2/."
    )


def main():
    st.set_page_config(page_title="Zmiany opon w F1", layout="wide")
    st.title("Przewidywanie zmian opon w F1")
    start, exp1, exp2, paper, replay = st.tabs(
        [
            "Start",
            "Eksperyment 1 — cała stawka (baseline)",
            "Eksperyment 2 — Verstappen",
            "Porównanie z artykułem",
            "Odtworzenie wyścigu",
        ]
    )
    with start:
        start_tab()
    with exp1:
        exp1_tab()
    with exp2:
        exp2_tab()
    with paper:
        paper_tab()
    with replay:
        replay_tab()


main()
