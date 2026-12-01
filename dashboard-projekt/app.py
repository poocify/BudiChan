import base64
import html
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from openai import OpenAI
from streamlit_folium import st_folium

from db import get_conn, init_db, load_device_locations

BERLIN_TZ = ZoneInfo("Europe/Berlin")
REFRESH_SECONDS = 15
# The API publishes a new 2-minute recording every 120 s; the countdown above the cards shows when
# the next one is expected (arrival of the newest recording + 120 s).
DATA_INTERVAL_SECONDS = 120
LOGO_PATH = Path(__file__).parent / "assets" / "budiai_logo.svg"
# Our own LLM, fine-tuned for Kaiserslautern.
MODEL_NAME = "BudiAI-0.8B-Lautre"
MODEL_URL = "https://huggingface.co/fliaght/BudiAI-0.8B-Lautre"
# Height of the history chart and the map, in px (stacked in the middle column).
CONTENT_HEIGHT = 240
# Height of the card column (chart + map + their headings), so all columns end at the same line.
CARD_COLUMN_HEIGHT = 2 * CONTENT_HEIGHT + 140
# The API delivers 2-minute recordings. The history chart shows them as they are (2 = raw points);
# a larger value groups them into blocks (counts summed, measurements averaged, speed = maximum).
CHART_BUCKET_MINUTES = 2
# BudiAI was trained on 15-minute windows, so its context groups the 2-minute recordings like that.
CONTEXT_WINDOW_MINUTES = 15
# Look: dark aubergine background with the colors of the Progress Pride flag, brightened a little so
# they read well on dark ground. Every parameter card has its own color.
PRIDE = {
    "red": "#ff5a6e",
    "orange": "#ff9f45",
    "yellow": "#ffd84d",
    "green": "#3fd68a",
    "blue": "#5b8cff",
    "violet": "#b46bff",
    "pink": "#f7a8c4",
    "skyblue": "#5bcefa",
    "brown": "#c08457",
}
RAINBOW = ["red", "orange", "yellow", "green", "blue", "violet"]
ACCENT = PRIDE["violet"]
MUTED = "#a99fbd"
BG = "#100c18"
PANEL_BORDER = "#2e2442"
METRIC_COLORS = {
    "vehicles": PRIDE["red"],
    "cars": PRIDE["orange"],
    "bicycles": PRIDE["yellow"],
    "pedestrians": PRIDE["green"],
    "count": PRIDE["green"],
    "temperature": PRIDE["blue"],
    "air_quality": PRIDE["violet"],
    "humidity": PRIDE["skyblue"],
    "noise": PRIDE["brown"],
    "pm2_5": PRIDE["brown"],
    "pm10": PRIDE["brown"],
    "max_speed": PRIDE["pink"],
    "speed": PRIDE["pink"],
}
# Map markers, one color per location (in SHOWN_DEVICES order).
DEVICE_COLORS = [PRIDE["pink"], PRIDE["skyblue"], PRIDE["yellow"], PRIDE["green"]]


def gradient(direction: str, names: list[str]) -> str:
    return f"linear-gradient({direction}, {', '.join(PRIDE[n] for n in names)})"


def stripes(colors: list[str]) -> str:
    """Hard-edged color bands, like a flag."""
    step = 100 / len(colors)
    bands = [f"{c} {i * step:.2f}% {(i + 1) * step:.2f}%" for i, c in enumerate(colors)]
    return f"linear-gradient(90deg, {', '.join(bands)})"


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


def metric_color(metric: str) -> str:
    return METRIC_COLORS.get(metric) or PRIDE[RAINBOW[sum(map(ord, metric)) % len(RAINBOW)]]


RAINBOW_H = gradient("90deg", RAINBOW)
RAINBOW_D = gradient("135deg", RAINBOW)
# Progress Pride flag: white, pink, light blue, brown, black, then the rainbow.
PROGRESS_STRIPE = stripes(
    ["#ffffff", PRIDE["pink"], PRIDE["skyblue"], "#7a4a2a", "#1d1626"] + [PRIDE[n] for n in RAINBOW]
)

# Devices shown on the dashboard, in display order. The first one is selected by default.
SHOWN_DEVICES = ["4", "3"]

# Known metrics in display order: (German label, unit, decimals, Material icon).
# Sensors the API adds later are shown too (with their raw name), after these.
METRICS = {
    "vehicles": ("Fahrzeuge", "", 0, "traffic"),
    "cars": ("Autos", "", 0, "directions_car"),
    "bicycles": ("Radfahrende", "", 0, "pedal_bike"),
    "pedestrians": ("Zu Fuß Gehende", "", 0, "directions_walk"),
    "count": ("Anzahl", "", 0, "tag"),
    "temperature": ("Temperatur", "°C", 1, "device_thermostat"),
    "air_quality": ("Luftqualität", "", 0, "air"),
    "humidity": ("Luftfeuchtigkeit", "%", 0, "water_drop"),
    "noise": ("Lärm", "dB", 1, "graphic_eq"),
    "pm2_5": ("PM2,5", "µg/m³", 1, "grain"),
    "pm10": ("PM10", "µg/m³", 1, "grain"),
    "max_speed": ("Höchstgeschwindigkeit", "m/s", 1, "speed"),
    "speed": ("Geschwindigkeit", "", 1, "speed"),
    "interval_min": ("Sendeintervall", "min", 0, "schedule"),
}
# Chatbot (OpenAI-compatible API, configured in .streamlit/secrets.toml [llm] or LLM_* env vars).
# BudiAI-0.8B-Lautre was fine-tuned with this system prompt (dataset fliaght/BudiAI-Lautre-SFT-DE-v2,
# system_prompt_de.txt); only the assistant's name is changed. Live data is passed the same way as in
# training: the question, then "Kontext: {json}".
SYSTEM_PROMPT = """Du bist BudiAI, ein lokaler Mobilitäts- und Umweltassistent für Kaiserslautern.

Du beantwortest Fragen zum Verkehr, zu Fußgängern, zur Temperatur, zur Luftqualität sowie zum lokalen Alltag, zur Geschichte und Kultur.

Antworte ausschließlich auf Deutsch, verständlich und kurz.

Nutze die bereitgestellten Messwerte und lokalen Informationen. Erfinde keine Daten oder Ereignisse. Unterscheide Beobachtungen von möglichen Ursachen. Weise auf fehlende oder veraltete Daten hin. Ziehe keine Rückschlüsse auf einzelne Personen oder Haushalte."""
# Classic questions from the training data.
CHAT_SUGGESTIONS = [
    "Wie sieht's bei uns mit dem Verkehr aus?",
    "Was fällt am PM2,5-Wert auf?",
    "Woher hat Lautern den Beinamen Barbarossastadt?",
    "Wer hat damals die Kaiserpfalz in Lautern bauen lassen?",
]
LLM_CONTEXT_TOKENS = 2048  # server limit for prompt + answer together
LLM_MAX_TOKENS = 320  # answer budget (server maximum: 1024); training answers are 1-3 sentences
CHAT_HEIGHT = 274  # height of the message area, in px
AVATARS = {"user": ":material/person:", "assistant": ":material/smart_toy:"}  # assistant -> logo if present
# Measurements in the names/units the model was trained on.
CONTEXT_MEASUREMENTS = {
    "vehicles": ("Fahrzeuge", "Durchfahrten"),
    "pedestrians": ("Fußgänger", "Passagen"),
    "pm2_5": ("PM2,5", "µg/m³"),
    "temperature": ("Außentemperatur", "°C"),
}
CONTEXT_AREA = {"4": "Innenstadt", "3": "Universitätsumfeld"}  # "Gebiet" categories from training
LOCATION_WORDS = {
    "3": ("campus", "uni", "hochschule", "rptu"),
    "4": ("kit 4", "kit4", "42", "eisenbahn", "bahnhof", "innenstadt"),
}
TOPIC_WORDS = {
    "vehicles": ("verkehr", "fahrzeug", "auto", "durchfahrt", "stau", "rad", "los", "voll"),
    "pedestrians": ("fußgänger", "fussgänger", "fuß", "fuss", "gehende", "passant", "leute", "menschen",
                    "unterwegs", "los", "voll"),
    "pm2_5": ("luft", "feinstaub", "pm", "atmen", "smog"),
    "temperature": ("temperatur", "warm", "wärm", "kalt", "kält", "grad", "frier", "jacke", "wetter"),
}
# Local facts from the training data, passed as "Ortsinformationen" for local-knowledge questions.
FACTS_PATH = Path(__file__).parent / "lautern_facts.json"
FACT_STOPWORDS = {"lautern", "kaiserslautern", "lautrer", "stadt", "eine", "einer", "einen", "dass", "diese",
                  "wann", "warum", "woher", "welche", "welcher", "wurde", "wurden", "haben", "hatte", "gibt"}
DATA_WORDS = ("gerade", "jetzt", "aktuell", "heute", "messwert", "messung", "sensor", "wert", "zähl", "hier", "bei uns")
WEEKDAYS_DE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

# Counters: per 2 minutes in /latest (cards), summed per 15 minutes in /day (history chart).
COUNT_METRICS = {"vehicles", "cars", "bicycles", "pedestrians", "count"}
BASE_COLUMNS = {"timestamp", "device_id", "is_simulated", "dt_local"}
HIDDEN_METRICS = {"interval_min"}  # device setting, not a measurement

# Air quality index of the German Umweltbundesamt (UBA-LQI), classes for hourly means in µg/m³.
# The worse of PM2,5 and PM10 decides. Source: umweltbundesamt.de, "Der Luftqualitätsindex (LQI)".
# Like the UBA, the dashboard classifies the mean of the last 60 minutes, not single readings.
AQ_CLASSES = [
    ("Sehr gut", "#50F0E6"),
    ("Gut", "#50CCAA"),
    ("Mäßig", "#F0E641"),
    ("Schlecht", "#FF5050"),
    ("Sehr schlecht", "#960032"),
]
AQ_LIMITS = {"pm2_5": (5, 15, 30, 50), "pm10": (9, 27, 54, 90)}  # upper bound of class 1..4

SUGGESTION_CSS = "\n".join(
    f".st-key-chat_suggest_{i} button {{ border-color: {rgba(PRIDE[c], 0.75)} !important; }}\n"
    f".st-key-chat_suggest_{i} button:hover {{ background: {rgba(PRIDE[c], 0.14)} !important; "
    f"border-color: {PRIDE[c]} !important; color: {PRIDE[c]} !important; }}"
    for i, c in enumerate(["pink", "skyblue", "yellow", "green", "orange", "violet"])
)
PAGE_CSS = f"""
<style>
/* Compact page: less padding, wider content. */
[data-testid="stMainBlockContainer"] {{ padding-top: 3.4rem; padding-bottom: 1rem; max-width: 1720px; }}
[data-testid="stHeader"] {{ background: transparent; }}
/* Progress Pride stripe along the top edge of the page. */
[data-testid="stHeader"]::after {{
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 6px; background: {PROGRESS_STRIPE};
}}
.bdc-header {{ display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; }}
.bdc-title {{
    font-size: 1.9rem; font-weight: 800; letter-spacing: -0.01em; line-height: 1.15;
    background: {RAINBOW_H}; -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.bdc-chip {{
    font-size: 0.68rem; font-weight: 800; letter-spacing: 0.08em; padding: 0.12rem 0.55rem;
    border-radius: 999px; background: {RAINBOW_H}; color: {BG};
}}
.bdc-chip.demo {{ background: {PRIDE["yellow"]}; }}
.bdc-chip .dot {{
    display: inline-block; width: 0.42rem; height: 0.42rem; border-radius: 50%;
    background: {BG}; margin-right: 0.35rem; animation: bdc-pulse 1.6s infinite;
}}
@keyframes bdc-pulse {{ 0% {{ opacity: 1; }} 50% {{ opacity: 0.25; }} 100% {{ opacity: 1; }} }}
.bdc-sub {{ color: {MUTED}; font-size: 0.85rem; }}
.bdc-motto {{
    font-weight: 700; background: {RAINBOW_H}; -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.bdc-loc {{ font-size: 1.05rem; font-weight: 650; }}
.bdc-meta {{ color: {MUTED}; font-size: 0.82rem; font-weight: 400; margin-left: 0.4rem; }}
.bdc-section {{ font-weight: 650; font-size: 0.95rem; display: flex; align-items: center; gap: 0.45rem; }}
/* Small rainbow dot in front of every section title. */
.bdc-section::before {{
    content: ""; width: 0.6rem; height: 0.6rem; border-radius: 50%; flex: none;
    background: conic-gradient({", ".join(PRIDE[n] for n in RAINBOW)}, {PRIDE["red"]});
}}
.bdc-cap {{ color: {MUTED}; font-size: 0.78rem; margin-top: 0.1rem; }}
.bdc-foot {{ color: {MUTED}; font-size: 0.78rem; text-align: center; margin-top: 0.4rem; }}
.bdc-foot-stripe {{ height: 4px; border-radius: 999px; background: {PROGRESS_STRIPE}; margin: 0.2rem auto 0.5rem; max-width: 220px; }}

/* Parameter cards: keyed container + invisible full-size button on top (whole card clickable).
   --bdc-c is the card's own color (set per card in render_cards). */
div[class*="st-key-pcard-"] {{
    position: relative;
    background: linear-gradient(120deg, color-mix(in srgb, var(--bdc-c, {ACCENT}) 13%, transparent), rgba(255, 255, 255, 0.015) 65%);
    border: 1px solid {PANEL_BORDER};
    border-left: 5px solid var(--bdc-c, {ACCENT});
    border-radius: 1.1rem;
    padding: 0.3rem 0.85rem 0.28rem 0.8rem;
    justify-content: center;
    transition: border-color 0.15s, box-shadow 0.15s, transform 0.15s;
}}
div[class*="st-key-pcard-"]:hover {{
    border-color: var(--bdc-c, {ACCENT});
    transform: translateY(-1px);
}}
div[class*="st-key-pcard-"] [data-testid="stMetricLabel"] {{ color: {MUTED}; }}
div[class*="st-key-pcard-"] [data-testid="stMetricLabel"] p {{ font-size: 0.8rem; }}
div[class*="st-key-pcard-"] [data-testid="stMetricLabel"] span[role="img"] {{ color: var(--bdc-c, {ACCENT}); }}
div[class*="st-key-pcard-"] [data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 700; }}
div[class*="st-key-pbtn-"] {{ position: absolute; inset: 0; z-index: 2; }}
div[class*="st-key-pbtn-"] .stButton,
div[class*="st-key-pbtn-"] button {{ width: 100%; height: 100%; }}
div[class*="st-key-pbtn-"] button {{ opacity: 0; cursor: pointer; }}

/* Card panel with the countdown bar to the next data update. */
.st-key-cardpanel {{
    border: 1px solid {PANEL_BORDER}; border-radius: 1.3rem; padding: 0.6rem 0.6rem 0.65rem 0.6rem;
    background: rgba(255, 255, 255, 0.015); gap: 0.45rem;
}}
.bdc-timer {{
    display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
    font-size: 0.76rem; line-height: 1.2rem; color: {MUTED}; white-space: nowrap;
}}
.bdc-timer b {{ color: {PRIDE["pink"]}; font-variant-numeric: tabular-nums; }}
.bdc-cd {{
    display: inline-block; height: 1.2rem; line-height: 1.2rem; overflow: hidden; vertical-align: top;
    min-width: 1.6em; text-align: right;
}}
.bdc-cd > span {{ display: block; }}
.bdc-timer-track {{ height: 6px; border-radius: 999px; background: #221a31; overflow: hidden; margin-top: 0.3rem; }}
.bdc-timer-fill {{ height: 100%; border-radius: 999px; background: {RAINBOW_H}; }}
.bdc-timer-fill.waiting {{ width: 100%; opacity: 0.4; animation: bdc-pulse 1.2s infinite; }}

/* Vertical card list. */
.st-key-cardlist {{ gap: 0.5rem; }}
div[class*="st-key-pcard-"] .stElementContainer:has([data-testid="stCaptionContainer"]) {{
    position: absolute; right: 0.85rem; bottom: 0.95rem; width: auto;
}}
div[class*="st-key-pcard-"] [data-testid="stCaptionContainer"],
div[class*="st-key-pcard-"] [data-testid="stCaptionContainer"] p {{
    font-size: 0.75rem; line-height: 1.2; margin: 0 !important; padding: 0;
}}
/* Example questions above the chat: pills, each in its own color. */
.st-key-chatsuggest button {{ padding: 0.15rem 0.65rem; min-height: 0; border-radius: 999px; }}
.st-key-chatsuggest button p {{ font-size: 0.78rem; white-space: normal; text-align: left; }}
{SUGGESTION_CSS}

/* Chat panel on the right: rainbow border and a soft glow. */
.st-key-chatpanel {{
    border: 2px solid transparent;
    background: linear-gradient(180deg, #1c1430, #120d1d 55%, {BG}) padding-box, {RAINBOW_D} border-box;
    border-radius: 1.3rem;
    padding: 0.8rem 0.9rem 0.85rem 0.9rem;
    gap: 0.6rem;
    box-shadow: 0 0 34px {rgba(PRIDE["violet"], 0.22)}, 0 0 60px {rgba(PRIDE["pink"], 0.08)};
}}
.bdc-chat-head {{ display: flex; align-items: center; gap: 0.65rem; }}
.bdc-logo img {{ width: 2.4rem; height: 2.4rem; display: block; filter: drop-shadow(0 0 10px {rgba(PRIDE["violet"], 0.5)}); }}
.bdc-chat-title {{
    font-size: 1.2rem; font-weight: 800; line-height: 1.1;
    background: {RAINBOW_H}; -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.bdc-chat-sub {{ color: {MUTED}; font-size: 0.78rem; }}
a.bdc-model {{
    display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.74rem; font-weight: 600;
    padding: 0.18rem 0.65rem; border-radius: 999px; border: 1px solid {rgba(PRIDE["pink"], 0.7)};
    background: {rgba(PRIDE["pink"], 0.10)}; color: {PRIDE["pink"]} !important; text-decoration: none !important;
}}
a.bdc-model:hover {{ border-color: {PRIDE["skyblue"]}; color: {PRIDE["skyblue"]} !important; }}
.bdc-model-dot {{
    width: 0.5rem; height: 0.5rem; border-radius: 50%;
    background: conic-gradient({", ".join(PRIDE[n] for n in RAINBOW)}, {PRIDE["red"]});
}}
.st-key-chatpanel [data-testid="stChatInput"] {{
    border: 1px solid {rgba(PRIDE["violet"], 0.7)}; border-radius: 1rem;
    box-shadow: 0 0 18px {rgba(PRIDE["violet"], 0.2)};
}}
.st-key-chatpanel [data-testid="stChatInputSubmitButton"] {{
    background: {RAINBOW_D} !important;
    color: {BG} !important;
    min-width: 2.5rem; min-height: 2.5rem; border-radius: 999px !important;
    box-shadow: 0 0 16px {rgba(PRIDE["pink"], 0.55)};
    opacity: 1 !important;
}}
.st-key-chatpanel [data-testid="stChatInputSubmitButton"] svg {{ color: {BG}; fill: {BG}; }}
.st-key-chatpanel [data-testid="stChatInputSubmitButton"]:hover {{ filter: brightness(1.12); }}
.st-key-chatpanel [data-testid="stChatMessage"] {{ padding: 0.35rem 0.5rem; }}

/* Phones: columns stack (Streamlit default); cards become a 2-column grid, header stays in one row. */
@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"] {{ padding: 3.4rem 0.75rem 1rem 0.75rem; }}
    .bdc-title {{ font-size: 1.5rem; }}
    /* Phones: only the motto, on its own line under the title. */
    .bdc-sub {{ flex-basis: 100%; margin-top: -0.55rem; font-size: 0.9rem; }}
    .bdc-sub-rest {{ display: none; }}
    .bdc-meta {{ display: block; margin-left: 0; }}
    .st-key-hdr [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; align-items: center; }}
    .st-key-hdr [data-testid="stColumn"] {{ min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }}
    .st-key-hdr [data-testid="stColumn"]:last-child {{ flex: 0 0 auto !important; }}
    .st-key-cardlist {{ display: grid !important; grid-template-columns: 1fr 1fr; gap: 0.5rem; }}
    div[class*="st-key-pcard-"] [data-testid="stMetricValue"] {{ font-size: 1.25rem; }}
    div[class*="st-key-pcard-"] {{ min-height: 0 !important; }}
    /* Narrow cards: notes ("Heute gesamt", "zuletzt …") go below the value instead of beside it. */
    div[class*="st-key-pcard-"] .stElementContainer:has([data-testid="stCaptionContainer"]) {{
        position: static; margin-top: -0.35rem;
    }}
}}
</style>
"""

# Dark map inside the Leaflet iframe: OpenStreetMap tiles (no API key needed) darkened with a
# CSS filter on the tile layer only, plus dark popups/tooltips.
MAP_CSS = """
<style>
.leaflet-container { background: #100c18; }
.leaflet-tile-pane { filter: invert(100%) hue-rotate(200deg) brightness(90%) contrast(88%) saturate(55%); }
.leaflet-control-attribution {
    background: rgba(16, 12, 24, 0.75) !important; color: #a99fbd; font-size: 9px; line-height: 1.3; padding: 0 4px;
}
.leaflet-control-attribution a { color: #f7a8c4; }
.leaflet-popup-content-wrapper, .leaflet-popup-tip {
    background: #1b1428; color: #f4efff; border: 1px solid rgba(180, 107, 255, 0.55);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), 0 0 18px rgba(180, 107, 255, 0.2);
}
.leaflet-popup-content-wrapper { border-radius: 14px; }
.leaflet-popup-content { margin: 10px 14px; }
.leaflet-container a.leaflet-popup-close-button { color: #a99fbd; }
.leaflet-tooltip { background: #1b1428; color: #f4efff; border: 1px solid #2e2442; }
.bdc-pop { min-width: 330px; }
.bdc-pop-grid { grid-template-columns: auto auto auto auto; }
@media (max-width: 480px) {
    .bdc-pop { min-width: 0; font-size: 10.5px !important; }
    .bdc-pop-grid { column-gap: 8px !important; }
    .leaflet-popup-content { margin: 8px 10px; }
}
</style>
"""

st.set_page_config(
    page_title="BuDiChan",
    page_icon=":material/sensors:",
    layout="wide",
)
init_db()


def metric_info(metric: str) -> tuple[str, str, int, str]:
    return METRICS.get(metric, (metric, "", 2, "sensors"))


def metric_label(metric: str) -> str:
    return metric_info(metric)[0]


def metric_axis_label(metric: str) -> str:
    label, unit, _, _ = metric_info(metric)
    return f"{label} ({unit})" if unit else label


def fmt_de(value: float, decimals: int = 1) -> str:
    """Format a number the German way: 1.234,5"""
    txt = f"{value:,.{decimals}f}"
    return txt.replace(",", "\0").replace(".", ",").replace("\0", ".")


def fmt_metric(metric: str, value: float) -> str:
    if metric == "air_quality":
        return AQ_CLASSES[int(value) - 1][0]
    _, unit, decimals, _ = metric_info(metric)
    txt = fmt_de(value, decimals)
    return f"{txt} {unit}" if unit else txt


def fmt_time(ts: pd.Timestamp) -> str:
    return ts.strftime("%d.%m.%Y %H:%M %Z").replace("CEST", "MESZ").replace("CET", "MEZ")


def css_key(metric: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", metric)


def ordered_metrics(columns) -> list[str]:
    known = [m for m in METRICS if m in columns and m not in HIDDEN_METRICS]
    extra = sorted(c for c in columns if c not in METRICS and c not in BASE_COLUMNS and c not in HIDDEN_METRICS)
    return known + extra


def device_name(device_id: str, locations: dict) -> str:
    return (locations.get(device_id) or {}).get("name") or f"Gerät {device_id}"


def aq_class(values: dict) -> int | None:
    """UBA air quality class 1 (sehr gut) .. 5 (sehr schlecht) from PM2,5 / PM10, or None."""
    classes = []
    for pm, limits in AQ_LIMITS.items():
        val = values.get(pm)
        if val is None or pd.isna(val):
            continue
        rounded = round(float(val))
        classes.append(next((i for i, limit in enumerate(limits) if rounded <= limit), len(limits)))
    return max(classes) + 1 if classes else None


def hourly_pm(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the PM columns by their rolling 60-minute mean (frame needs a dt_local column)."""
    if frame.empty:
        return frame
    frame = frame.sort_values("dt_local").reset_index(drop=True)
    index = pd.DatetimeIndex(frame["dt_local"])
    for pm in AQ_LIMITS:
        if pm in frame.columns:
            values = pd.Series(pd.to_numeric(frame[pm], errors="coerce").to_numpy(), index=index)
            frame[pm] = values.rolling("60min").mean().to_numpy()
    return frame


def card_values(raw: dict[str, float]) -> dict[str, float]:
    """Values for cards/popups: the two PM values are replaced by the air quality class."""
    values = {m: v for m, v in raw.items() if m not in AQ_LIMITS}
    level = aq_class(raw)
    if level is not None:
        values["air_quality"] = float(level)
    order = list(METRICS)
    return dict(sorted(values.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))


def format_berlin_time(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return dt.dt.tz_convert(BERLIN_TZ)


def get_demo_dataframe() -> pd.DataFrame:
    base = datetime.now(BERLIN_TZ).replace(minute=0, second=0, microsecond=0)
    rows = []
    for i in range(6):
        ts = (base - timedelta(minutes=(5 - i) * 15)).isoformat()
        rows.append(
            {
                "timestamp": ts,
                "device_id": "4",
                "count": 12 + i * 3,
                "temperature": round(5.2 + i * 0.2, 1),
                "humidity": 76.0 - i,
                "noise": round(54.0 + i * 1.1, 1),
                "pm2_5": round(7.5 + i * 0.3, 1),
                "speed": round(28.0 + i * 1.5, 1),
                "is_simulated": 1,
            }
        )
    return pd.DataFrame(rows)


def load_live_dataframe(devices: list[str]) -> pd.DataFrame:
    if not devices:
        return pd.DataFrame()
    with get_conn() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            )
        }
        if "api_readings" not in tables:
            return pd.DataFrame()

        placeholders = ",".join("?" * len(devices))
        raw_df = pd.read_sql_query(
            f"""
            SELECT device_id, metric, ts, value
            FROM api_readings
            WHERE value IS NOT NULL AND device_id IN ({placeholders})
            ORDER BY id DESC
            LIMIT 5000
            """,
            conn,
            params=list(devices),
        )

    if raw_df.empty:
        return pd.DataFrame()

    pivoted = (
        raw_df.pivot_table(
            index=["ts", "device_id"],
            columns="metric",
            values="value",
            aggfunc="last",
        )
        .reset_index()
        .rename(columns={"ts": "timestamp"})
    )
    pivoted.columns.name = None
    pivoted["is_simulated"] = 0
    return pivoted.sort_values("timestamp").reset_index(drop=True)


def today_raw(df: pd.DataFrame, device_id: str, metrics: list[str], demo: bool) -> pd.DataFrame:
    """Today's (German local day) 2-minute recordings of some metrics for one device."""
    today = datetime.now(BERLIN_TZ).date()
    if demo:
        rows = df[(df["device_id"].astype(str) == device_id) & (df["dt_local"].dt.date == today)]
        return rows[["dt_local"] + [m for m in metrics if m in rows.columns]].copy()

    # Timestamps are stored in German local time, so the local date is the string prefix.
    placeholders = ",".join("?" * len(metrics))
    with get_conn() as conn:
        raw = pd.read_sql_query(
            f"""
            SELECT ts, metric, value
            FROM api_readings
            WHERE device_id = ? AND metric IN ({placeholders}) AND ts LIKE ? AND value IS NOT NULL
            """,
            conn,
            params=[device_id, *metrics, f"{today.isoformat()}%"],
        )
    if raw.empty:
        return pd.DataFrame(columns=["dt_local"])
    frame = raw.pivot_table(index="ts", columns="metric", values="value", aggfunc="last").reset_index()
    frame.columns.name = None
    frame["dt_local"] = format_berlin_time(frame["ts"])
    return frame.drop(columns=["ts"])


def bucketize(frame: pd.DataFrame, minutes: int, drop_unfinished: bool) -> pd.DataFrame:
    """Group recordings into blocks: counts summed, speed = maximum, everything else averaged."""
    if frame.empty or minutes <= 2:
        return frame
    frame = frame.copy()
    frame["dt_local"] = frame["dt_local"].dt.floor(f"{minutes}min")
    agg = {
        c: ("sum" if c in COUNT_METRICS else "max" if c in ("max_speed", "speed") else "mean")
        for c in frame.columns
        if c != "dt_local"
    }
    grouped = frame.groupby("dt_local", as_index=False).agg(agg)
    if drop_unfinished:
        # The current block is still filling up; a partial sum would look like a drop.
        now = pd.Timestamp.now(tz=BERLIN_TZ)
        grouped = grouped[grouped["dt_local"] + pd.Timedelta(minutes=minutes) <= now]
    return grouped


def today_frame(
    df: pd.DataFrame, device_id: str, metrics: list[str], demo: bool, minutes: int = CHART_BUCKET_MINUTES
) -> pd.DataFrame:
    """Today's values in finished blocks of `minutes` (2 = the raw 2-minute recordings)."""
    return bucketize(today_raw(df, device_id, metrics, demo), minutes, drop_unfinished=not demo)


def today_history(df: pd.DataFrame, device_id: str, metric: str, demo: bool) -> pd.DataFrame:
    if metric == "air_quality":
        frame = hourly_pm(today_frame(df, device_id, list(AQ_LIMITS), demo))
        frame["value"] = [aq_class(row) for row in frame.to_dict("records")]
    else:
        frame = today_frame(df, device_id, [metric], demo)
        frame["value"] = frame[metric] if metric in frame.columns else None
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    hist = frame.dropna(subset=["dt_local", "value"]).sort_values("dt_local")
    # Plot in wall-clock time.
    hist["dt_plot"] = pd.to_datetime(hist["dt_local"]).dt.tz_localize(None)
    return hist


def last_known_values(device_id: str) -> dict[str, tuple[float, pd.Timestamp]]:
    """Newest stored value of every parameter a device has ever reported: {metric: (value, time)}."""
    with get_conn() as conn:
        # SQLite returns the value of the row that holds MAX(ts).
        rows = conn.execute(
            "SELECT metric, value, MAX(ts) AS ts FROM api_readings "
            "WHERE device_id = ? AND value IS NOT NULL GROUP BY metric",
            (device_id,),
        ).fetchall()
    known = {}
    for row in rows:
        ts = pd.to_datetime(row["ts"], errors="coerce", utc=True)
        if row["metric"] not in HIDDEN_METRICS and pd.notna(ts):
            known[row["metric"]] = (float(row["value"]), ts.tz_convert(BERLIN_TZ))
    return known


def latest_by_device(df: pd.DataFrame, devices: list[str], demo: bool = False) -> dict:
    """Newest recording of each device.

    Some parameters are not in every recording (e.g. no speed when no vehicle was measured).
    Their card stays visible with the last stored value; "stale" holds the time of that value.
    """
    latest = {}
    for dev_id in devices:
        dev_rows = df[df["device_id"].astype(str) == dev_id]
        if dev_rows.empty:
            continue
        dev_dt = dev_rows["dt_local"].max()
        row = dev_rows[dev_rows["dt_local"] == dev_dt].iloc[-1]
        raw = {}
        for m in ordered_metrics(dev_rows.columns):
            val = pd.to_numeric(row[m], errors="coerce")
            if pd.notna(val):
                raw[m] = float(val)
        stale = {}
        if not demo:
            for m, (val, ts) in last_known_values(dev_id).items():
                if m not in raw:
                    raw[m] = val
                    stale[m] = ts
        # Air quality from the PM means of the last 60 minutes.
        last_hour = dev_rows[dev_rows["dt_local"] > dev_dt - pd.Timedelta(minutes=60)]
        for pm in AQ_LIMITS:
            if pm in last_hour.columns:
                mean = pd.to_numeric(last_hour[pm], errors="coerce").mean()
                if pd.notna(mean):
                    raw[pm] = float(mean)
                    stale.pop(pm, None)
        # The PM values only appear as the air quality card.
        old_pm = [stale.pop(pm) for pm in AQ_LIMITS if pm in stale]
        if old_pm:
            stale["air_quality"] = min(old_pm)
        latest[dev_id] = {"dt": dev_dt, "values": card_values(raw), "stale": stale}
    return latest


def stale_label(ts: pd.Timestamp) -> str:
    """'zuletzt 19:54' for today, 'zuletzt 27.11. 19:54' for older values."""
    if ts.date() == datetime.now(BERLIN_TZ).date():
        return f"zuletzt {ts:%H:%M}"
    return f"zuletzt {ts:%d.%m. %H:%M}"


def today_totals(df: pd.DataFrame, device_id: str, demo: bool) -> dict[str, float]:
    """Counts since 00:00 today: the sum of all of today's 2-minute recordings."""
    counts = [m for m in METRICS if m in COUNT_METRICS]
    rows = today_raw(df, device_id, counts, demo)
    return {m: float(rows[m].sum()) for m in counts if m in rows.columns and rows[m].notna().any()}


def last_arrival() -> pd.Timestamp | None:
    """When the newest recording reached the database (ingested_at of the newest slot)."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT MIN(ingested_at) AS t FROM api_readings WHERE ts = (SELECT MAX(ts) FROM api_readings)"
        ).fetchone()
    try:
        return pd.Timestamp(row["t"]).tz_convert(BERLIN_TZ) if row and row["t"] else None
    except (ValueError, TypeError):
        return None


def timer_html(demo: bool, auto_refresh: bool) -> tuple[str, str]:
    """(css rules, markup) of the countdown bar to the next expected recording.

    CSS animations keep the bar and the seconds ticking between reruns. st.html drops <style> blocks
    that are mixed with markup, so the rules go into the card style block (render_cards).
    """
    if demo:
        return "", "<div class='bdc-timer'><span>Demo-Modus</span><span>keine Live-Daten</span></div>"
    arrival = last_arrival()
    if not auto_refresh or arrival is None:
        return "", "<div class='bdc-timer'><span>Automatische Aktualisierung aus</span></div>"
    elapsed = (pd.Timestamp.now(tz=BERLIN_TZ) - arrival).total_seconds()
    remaining = int(DATA_INTERVAL_SECONDS - elapsed)
    if remaining <= 0:
        return "", (
            "<div class='bdc-timer'><span>Neue Daten werden erwartet …</span></div>"
            "<div class='bdc-timer-track'><div class='bdc-timer-fill waiting'></div></div>"
        )
    start = remaining / DATA_INTERVAL_SECONDS * 100
    uid = f"t{int(arrival.timestamp())}{remaining}"
    # Ticking seconds without JavaScript: a column of numbers that moves up one line per second.
    # (No "<" in this CSS: st.html's sanitizer removes <style> blocks that contain one.)
    css = f"""
@keyframes bdc-drain-{uid} {{ from {{ width: {start:.1f}%; }} to {{ width: 0%; }} }}
@keyframes bdc-roll-{uid} {{ from {{ transform: translateY(0); }} to {{ transform: translateY(-{remaining * 1.2:.1f}rem); }} }}
.bdc-fill-{uid} {{ animation: bdc-drain-{uid} {remaining}s linear forwards; }}
.bdc-strip-{uid} {{ animation: bdc-roll-{uid} {remaining}s steps({remaining}) forwards; }}
"""
    digits = "<br>".join(str(n) for n in range(remaining, -1, -1))
    markup = f"""
<div class='bdc-timer'><span>Nächste Daten in <b class='bdc-cd'><span class='bdc-strip-{uid}'>{digits}</span></b> s</span>
<span>Stand {arrival:%H:%M}</span></div>
<div class='bdc-timer-track'><div class='bdc-timer-fill bdc-fill-{uid}' style='width:{start:.1f}%'></div></div>
"""
    return css, markup


def select_metric(metric: str) -> None:
    st.session_state["selected_metric"] = metric


def render_cards(
    values: dict[str, float],
    selected: str,
    totals: dict[str, float],
    timer: tuple[str, str],
    stale: dict[str, pd.Timestamp] | None = None,
) -> None:
    """Parameter cards as a vertical list (a 2-column grid on phones, see PAGE_CSS)."""
    styles = [f"div.st-key-pcard-{css_key(m)} {{ --bdc-c: {metric_color(m)}; }}" for m in values]
    sel = metric_color(selected)
    styles.append(
        f"div.st-key-pcard-{css_key(selected)} {{ border-color: {sel}; "
        f"box-shadow: 0 0 0 1px {sel}, 0 0 24px {rgba(sel, 0.3)}; }}"
    )
    if "air_quality" in values:
        color = AQ_CLASSES[int(values["air_quality"]) - 1][1]
        styles.append(f'div.st-key-pcard-air_quality [data-testid="stMetricValue"] {{ color: {color}; }}')
    # Same total height for every location: the cards share the column height (minus the timer).
    gap = 8
    card_height = max(70, (CARD_COLUMN_HEIGHT - 58 - gap * (len(values) - 1)) / max(len(values), 1))
    styles.append(f'div[class*="st-key-pcard-"] {{ min-height: {card_height:.1f}px; }}')
    timer_css, timer_markup = timer
    styles.append(timer_css)
    st.html(f"<style>{''.join(styles)}</style>")

    panel = st.container(key="cardpanel")
    panel.html(timer_markup)
    with panel.container(key="cardlist", gap="small"):
        for metric, value in values.items():
            label, _, _, icon = metric_info(metric)
            with st.container(key=f"pcard-{css_key(metric)}"):
                st.metric(f":material/{icon}: {label}", fmt_metric(metric, value))
                notes = []
                if metric in totals:
                    notes.append(f"Heute gesamt: **{fmt_de(totals[metric], 0)}**")
                if stale and metric in stale:
                    notes.append(f":material/history: {stale_label(stale[metric])}")
                if notes:
                    st.caption(" · ".join(notes))
                st.button(
                    f"Heutigen Verlauf anzeigen: {label}",
                    key=f"pbtn-{css_key(metric)}",
                    on_click=select_metric,
                    args=(metric,),
                )


def render_history(df: pd.DataFrame, device_id: str, name: str, metric: str, demo: bool) -> None:
    st.html(
        f"<div class='bdc-section'>Heutiger Verlauf · {html.escape(metric_label(metric))}</div>"
        f"<div class='bdc-cap'>{datetime.now(BERLIN_TZ):%d.%m.%Y} · {CHART_BUCKET_MINUTES}-Minuten-Werte · "
        "andere Kachel anklicken zum Wechseln</div>"
    )
    hist = today_history(df, device_id, metric, demo)
    if hist.empty:
        st.info("Für heute liegen für diesen Wert noch keine Messungen vor.")
        return

    if metric == "air_quality":
        levels = hist["value"].astype(int)
        fig = go.Figure(
            go.Scatter(
                x=hist["dt_plot"],
                y=levels,
                mode="lines+markers",
                line={"shape": "hv", "color": "rgba(244, 239, 255, 0.35)", "width": 2},
                marker={"size": 9 if len(levels) <= 120 else 4, "color": [AQ_CLASSES[lv - 1][1] for lv in levels]},
                text=[AQ_CLASSES[lv - 1][0] for lv in levels],
                hovertemplate="%{x|%H:%M} · %{text}<extra></extra>",
            )
        )
        fig.update_yaxes(
            range=[0.5, 5.5],
            tickvals=[1, 2, 3, 4, 5],
            ticktext=[name for name, _ in AQ_CLASSES],
            title=None,
        )
    else:
        _, unit, decimals, _ = metric_info(metric)
        color = metric_color(metric)
        non_negative = hist["value"].min() >= 0
        fig = go.Figure(
            go.Scatter(
                x=hist["dt_plot"],
                y=hist["value"],
                mode="lines+markers" if len(hist) <= 120 else "lines",
                line={"color": color, "width": 2},
                marker={"size": 5, "color": color},
                fill="tozeroy" if non_negative else None,
                fillcolor=rgba(color, 0.14),
                hovertemplate=f"%{{x|%H:%M}} · %{{y:.{decimals}f}} {unit}<extra></extra>",
            )
        )
        fig.update_yaxes(
            title=f"{metric_label(metric)} pro {CHART_BUCKET_MINUTES} min" if metric in COUNT_METRICS else metric_axis_label(metric),
            rangemode="nonnegative" if non_negative else "normal",
        )

    day_start = datetime.now(BERLIN_TZ).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    fig.update_xaxes(range=[day_start, day_start + timedelta(days=1)], tickformat="%H:%M", title=None)
    fig.update_layout(separators=",.", height=CONTENT_HEIGHT, margin={"l": 10, "r": 10, "t": 6, "b": 6}, showlegend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def popup_html(name: str, device_id: str, current: dict) -> str:
    cells = []
    stale = current.get("stale", {})
    for m, v in current["values"].items():
        style = f"color:{AQ_CLASSES[int(v) - 1][1]};" if m == "air_quality" else ""
        when = (
            f" <span style='color:{MUTED};font-weight:400;font-size:0.85em'>({stale[m]:%H:%M})</span>"
            if m in stale
            else ""
        )
        cells.append(
            f"<div style='color:{MUTED}'>{html.escape(metric_label(m))}</div>"
            f"<div style='text-align:right;font-weight:600;{style}'>{html.escape(fmt_metric(m, v))}{when}</div>"
        )
    return (
        "<div class='bdc-pop' style='font-family:sans-serif;font-size:12px'>"
        f"<div style='font-weight:700;font-size:13px'>{html.escape(name)}</div>"
        f"<div style='color:{MUTED};margin-bottom:6px'>ID {html.escape(device_id)} · {fmt_time(current['dt'])}</div>"
        "<div class='bdc-pop-grid' style='display:grid;column-gap:12px;row-gap:2px'>"
        f"{''.join(cells)}</div></div>"
    )


def device_color(device_id: str) -> str:
    index = SHOWN_DEVICES.index(device_id) if device_id in SHOWN_DEVICES else int(device_id or 0)
    return DEVICE_COLORS[index % len(DEVICE_COLORS)]


def render_map(devices: list[str], latest: dict, locations: dict) -> None:
    st.html(
        "<div class='bdc-section'>Unsere Messstellen</div>"
        "<div class='bdc-cap'>Punkt antippen oder anklicken, um den Standort zu wechseln</div>"
    )
    points = []
    for dev_id in devices:
        loc = locations.get(dev_id)
        if loc and dev_id in latest:
            points.append({"dev_id": dev_id, "name": device_name(dev_id, locations), **loc})

    if not points:
        st.info("Für die ausgewählten Geräte sind keine Kartenkoordinaten hinterlegt.")
        return

    avg_lat = sum(p["lat"] for p in points) / len(points)
    avg_lon = sum(p["lon"] for p in points) / len(points)
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=13, tiles="OpenStreetMap")
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    for p in points:
        color = device_color(p["dev_id"])
        folium.CircleMarker(
            location=[p["lat"], p["lon"]],
            radius=12,
            color=color,
            weight=3,
            fill=True,
            fill_color=color,
            fill_opacity=0.4,
            popup=folium.Popup(popup_html(p["name"], p["dev_id"], latest[p["dev_id"]]), max_width=460),
            tooltip=f"{p['name']} – antippen für aktuelle Werte",
        ).add_to(m)
    # Keep the markers in the lower part of the map: a popup opens above its marker, and with
    # room there Leaflet does not pan the other marker out of view.
    lats = [p["lat"] for p in points]
    lons = [p["lon"] for p in points]
    m.fit_bounds(
        [[min(lats), min(lons)], [max(lats), max(lons)]],
        padding_top_left=(60, 120),
        padding_bottom_right=(60, 34),
        max_zoom=15,
    )

    def on_map_click() -> None:
        clicked = (st.session_state.get("device_map") or {}).get("last_object_clicked")
        if not clicked or clicked.get("lat") is None:
            return
        nearest = min(
            points,
            key=lambda p: (p["lat"] - clicked["lat"]) ** 2 + (p["lon"] - clicked["lng"]) ** 2,
        )
        st.session_state["selected_device"] = nearest["dev_id"]

    st_folium(
        m,
        key="device_map",
        width=None,
        height=CONTENT_HEIGHT,
        returned_objects=["last_object_clicked"],
        on_change=on_map_click,
    )


def llm_config() -> dict | None:
    try:
        cfg = dict(st.secrets["llm"])
    except Exception:
        cfg = {}
    for key, env in (("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"), ("model", "LLM_MODEL")):
        cfg[key] = cfg.get(key) or os.getenv(env, "")
    return cfg if all(cfg.get(k) for k in ("api_key", "base_url", "model")) else None


@st.cache_resource
def llm_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60)


def time_of_day(hour: int) -> str:
    if hour < 5 or hour >= 22:
        return "Nacht"
    if hour < 9:
        return "Morgen"
    if hour < 11:
        return "Vormittag"
    if hour < 14:
        return "Mittag"
    if hour < 17:
        return "Nachmittag"
    return "Abend"


def mentions(text: str, words) -> bool:
    """True if one of the words starts a word in text ("rad" matches "Radweg", not "gerade")."""
    return any(re.search(r"\b" + re.escape(w), text) for w in words)


@st.cache_data
def load_facts() -> list[str]:
    try:
        return json.loads(FACTS_PATH.read_text(encoding="utf-8"))["facts"]
    except (OSError, ValueError, KeyError):
        return []


def fact_words(text: str) -> set[str]:
    words = re.findall(r"[a-zäöüß0-9]+", text.lower())
    return {w for w in words if len(w) >= 4 and w not in FACT_STOPWORDS}


def fact_score(question_words: set[str], fact: str) -> int:
    """2 points per whole-word match, 1 per shared word beginning (e.g. "Barbarossa" ~ "Barbarossastadt")."""
    words = fact_words(fact)
    stems = {w[:5] for w in words}
    return sum(2 if w in words else 1 if w[:5] in stems else 0 for w in question_words)


def find_facts(question: str) -> list[str]:
    """The best-matching local fact; the runner-up too if it scores the same (training used 1-2 facts)."""
    q = fact_words(question)
    scored = sorted(((fact_score(q, f), f) for f in load_facts()), key=lambda s: -s[0])
    if not scored or scored[0][0] == 0:
        return []
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return [scored[0][1], scored[1][1]]
    return [scored[0][1]]


def plan_context(question: str) -> tuple[str | None, list[str]]:
    """Decide on demand which live data a question needs: (device or None, measurements)."""
    q = question.lower()
    device = next((d for d, words in LOCATION_WORDS.items() if mentions(q, words)), None)
    topics = [m for m, words in TOPIC_WORDS.items() if mentions(q, words)]
    if device is None and not topics and not mentions(q, DATA_WORDS):
        return None, []  # e.g. history or culture question: no sensor data, like in training
    device = device or st.session_state.get("selected_device") or SHOWN_DEVICES[0]
    return device, topics or list(CONTEXT_MEASUREMENTS)


def build_context(device: str, metrics: list[str], demo: bool) -> tuple[dict, str]:
    """Kontext JSON in the training format from the newest finished 15-minute window."""
    df = get_demo_dataframe() if demo else load_live_dataframe(SHOWN_DEVICES)
    if not df.empty:
        df["dt_local"] = format_berlin_time(df["timestamp"])
    sources = {m: ("count" if demo and m == "vehicles" else m) for m in metrics}
    frame = (
        today_frame(df, device, list(sources.values()), demo, minutes=CONTEXT_WINDOW_MINUTES)
        if not df.empty
        else pd.DataFrame()
    )
    name = device_name(device, load_device_locations())
    now = datetime.now(BERLIN_TZ)
    context = {
        "Datenart": "Messung",
        "Gebiet": CONTEXT_AREA.get(device, name),
        "Standort": name,
        "Tag": WEEKDAYS_DE[now.weekday()],
        "Tageszeit": time_of_day(now.hour),
        "Zeitfenster in Minuten": CONTEXT_WINDOW_MINUTES,
        "Messungen": {},
        # As in training: environment values vs. one hour earlier. There is no weekly baseline for
        # counts yet, so counts get no comparison (Vergleich = null, also a training case).
        "Vergleichsbasis": "Umweltwerte vor einer Stunde; Zählungen zur gleichen Wochenzeit",
    }
    if frame.empty:
        for m in metrics:
            label, unit = CONTEXT_MEASUREMENTS[m]
            context["Messungen"][label] = {"Messwert": None, "Einheit": unit, "Status": "fehlt"}
        return context, f"{name} · keine Messwerte von heute"

    frame = frame.sort_values("dt_local")
    last = frame.iloc[-1]
    start = last["dt_local"]
    end = start + pd.Timedelta(minutes=CONTEXT_WINDOW_MINUTES)
    earlier = frame[frame["dt_local"] <= start - pd.Timedelta(minutes=60)]
    previous = earlier.iloc[-1] if not earlier.empty else None
    age = max(0, int((now - end).total_seconds() // 60))
    context["Fensterende"] = f"{end:%H:%M}"
    for m in metrics:
        label, unit = CONTEXT_MEASUREMENTS[m]
        value = pd.to_numeric(last.get(sources[m]), errors="coerce")
        entry = {"Messwert": None, "Einheit": unit, "Status": "fehlt", "Alter in Minuten": age,
                 "Vergleich": None, "Differenz": None, "Abweichung in Prozent": None}
        if pd.notna(value):
            value = int(round(float(value))) if m in COUNT_METRICS else round(float(value), 1)
            entry.update(Messwert=value, Status="gültig" if age <= 30 else "veraltet")
            compare = None
            if previous is not None and m not in COUNT_METRICS:
                compare = pd.to_numeric(previous.get(sources[m]), errors="coerce")
            if compare is not None and pd.notna(compare):
                compare = round(float(compare), 1)
                entry.update(Vergleich=compare, Differenz=round(value - compare, 1))
                if compare:
                    entry["Abweichung in Prozent"] = round((value - compare) / compare * 100, 1)
        context["Messungen"][label] = entry
    labels = ", ".join(CONTEXT_MEASUREMENTS[m][0] for m in metrics)
    return context, f"{name} · {start:%H:%M}–{end:%H:%M} · {labels}"


def estimate_tokens(text: str) -> int:
    # About 3 characters per token for German text with JSON; deliberately conservative.
    return len(text) // 3 + 4


def fit_history(history: list, new_message: str) -> list:
    """Oldest messages are dropped until prompt + answer fit into the model's context window."""
    budget = LLM_CONTEXT_TOKENS - LLM_MAX_TOKENS - 64
    kept = list(history)
    used = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(new_message)
    while kept and used + sum(estimate_tokens(m["content"]) for m in kept) > budget:
        kept = kept[2:] if len(kept) >= 2 else []
    return kept


def stream_answer(stream, state: dict):
    """Yield the answer text and remember why generation stopped (e.g. "length")."""
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            state["finish"] = choice.finish_reason
        if choice.delta and choice.delta.content:
            yield choice.delta.content


def answer_question(prompt: str, history: list, cfg: dict, demo: bool) -> None:
    """Show the question, attach live data if needed, stream BudiAI's answer, keep the history."""
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            device, metrics = plan_context(prompt)
            content, note, context = prompt, "ohne Messdaten", None
            if device is not None:
                context, note = build_context(device, metrics, demo)
            else:
                facts = find_facts(prompt)
                if facts:
                    context = {"Ortsinformationen": facts}
                    note = f"{len(facts)} Ortsinformation(en) aus dem Lautern-Datensatz"
            if context is not None:
                content = f"{prompt}\n\nKontext: {json.dumps(context, ensure_ascii=False, separators=(',', ':'))}"
            sent_history = fit_history(history, content)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages += [{"role": m["role"], "content": m["content"]} for m in sent_history]
            messages.append({"role": "user", "content": content})
            stream = llm_client(cfg["base_url"], cfg["api_key"]).chat.completions.create(
                model=cfg["model"],
                messages=messages,
                stream=True,
                temperature=0.2,
                max_tokens=LLM_MAX_TOKENS,
            )
            state = {}
            answer = st.write_stream(stream_answer(stream, state))
            if state.get("finish") == "length":
                answer = f"{answer} …"
                note += " · Antwort wegen Token-Limit gekürzt"
            st.caption(f":material/database: {note}")
            history.append({"role": "user", "content": content, "display": prompt})
            history.append({"role": "assistant", "content": answer, "note": note})
        except Exception as exc:
            st.error(f"BudiAI ist gerade nicht erreichbar: {exc}")


@st.cache_data
def logo_img() -> str:
    """The BudiAI logo as <img> with a data URI (st.html does not keep inline SVG)."""
    try:
        data = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    except OSError:
        return ""
    return f"<img src='data:image/svg+xml;base64,{data}' alt='BudiAI'>"


@st.fragment
def chat_panel(demo: bool) -> None:
    if LOGO_PATH.exists():
        AVATARS["assistant"] = str(LOGO_PATH)
    with st.container(key="chatpanel"):
        head, clear_col = st.columns([4, 1], vertical_alignment="center")
        head.html(
            f"<div class='bdc-chat-head'><div class='bdc-logo'>{logo_img()}</div>"
            "<div><div class='bdc-chat-title'>BudiAI</div>"
            "<div class='bdc-chat-sub'>Eigenes LLM – speziell für Kaiserslautern feinabgestimmt</div></div></div>"
        )
        st.markdown(
            f"<a class='bdc-model' href='{MODEL_URL}' target='_blank' rel='noopener'>"
            f"<span class='bdc-model-dot'></span>{MODEL_NAME} · selbst trainiert · auf Hugging Face ↗</a>",
            unsafe_allow_html=True,
        )
        cfg = llm_config()
        if cfg is None:
            st.info("Chatbot nicht eingerichtet: `[llm]` in `.streamlit/secrets.toml` fehlt.")
            return

        history = st.session_state.setdefault("chat", [])
        if history and clear_col.button("Leeren", icon=":material/delete:", type="tertiary", key="chat_clear"):
            history.clear()

        # Example questions on top, always visible.
        prompt = None
        with st.container(horizontal=True, gap="small", key="chatsuggest"):
            for i, question in enumerate(CHAT_SUGGESTIONS):
                if st.button(question, key=f"chat_suggest_{i}", type="secondary"):
                    prompt = question

        box = st.container(height=CHAT_HEIGHT, border=False, autoscroll=True)
        with box:
            if not history:
                with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                    st.markdown(
                        "Hallo und willkommen – schön, dass du da bist! Ich bin **BudiAI**, unser eigenes "
                        "Sprachmodell, speziell für Kaiserslautern feinabgestimmt. Hier sind alle Fragen "
                        "willkommen, egal wer du bist. Frag mich zu Verkehr, Menschen zu Fuß, Temperatur und "
                        "Luft an den Messstellen oder zu Lautern. Ohne Ortsangabe nutze ich den Standort, "
                        "der links ausgewählt ist."
                    )
            for msg in history:
                with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
                    st.markdown(msg.get("display", msg["content"]))
                    if msg.get("note"):
                        st.caption(f":material/database: {msg['note']}")

        typed = st.chat_input("Deine Frage an BudiAI …", key="chat_input")
        prompt = typed or prompt
        if prompt:
            with box:
                answer_question(prompt, history, cfg, demo)


st.html(PAGE_CSS)

# Header: title on the left, settings on the right.
head_left, head_right = st.container(key="hdr").columns([6, 1], vertical_alignment="center")
with head_right.popover("Einstellungen", icon=":material/tune:", width="stretch"):
    safe_mode = st.toggle(
        "Demo-Modus (simulierte Ersatzdaten)",
        value=False,
        help="Zeigt feste Beispieldaten, falls Netzwerk oder Live-Sensoren während der Präsentation nicht verfügbar sind.",
    )
    auto_refresh = st.checkbox(
        f"Automatisch aktualisieren (alle {REFRESH_SECONDS} s)",
        value=not safe_mode,
    )
    selected_devices = st.multiselect(
        "Geräte",
        options=SHOWN_DEVICES,
        default=SHOWN_DEVICES,
    )
if safe_mode:
    chip = "<span class='bdc-chip demo'>DEMO</span>"
elif auto_refresh:
    chip = "<span class='bdc-chip'><span class='dot'></span>LIVE</span>"
else:
    chip = ""
head_left.html(
    f"<div class='bdc-header'><div class='bdc-title'>BuDiChan</div>{chip}"
    "<div class='bdc-sub'><span class='bdc-motto'>Lautern ist bunt</span><span class='bdc-sub-rest'> · "
    "Live-Daten für alle, die hier leben, lernen und lieben · Zeiten in deutscher Ortszeit</span></div></div>"
)


# A fragment re-runs on its own timer, so clicks on cards and the map respond immediately
# instead of waiting for a blocking sleep.
@st.fragment(run_every=REFRESH_SECONDS if auto_refresh and not safe_mode else None)
def dashboard() -> None:
    if safe_mode:
        st.warning("Demo-Modus aktiv: Es werden simulierte Beispielwerte angezeigt.")
        df = get_demo_dataframe()
    else:
        df = load_live_dataframe(SHOWN_DEVICES)

    if df.empty:
        st.info(
            "Noch keine Live-Daten in `api_readings`. Bitte sicherstellen, dass `api_ingest.py` läuft, "
            "oder unter **Einstellungen** den Demo-Modus aktivieren."
        )
        return

    if not selected_devices:
        st.info("Bitte unter **Einstellungen** mindestens ein Gerät auswählen.")
        return

    df["dt_local"] = format_berlin_time(df["timestamp"])
    df = df.dropna(subset=["dt_local"]).sort_values("dt_local").reset_index(drop=True)
    filtered = df[df["device_id"].astype(str).isin(selected_devices)].copy()
    present = set(filtered["device_id"].astype(str))
    devices = [d for d in selected_devices if d in present]
    if not devices:
        st.info("Für die ausgewählten Geräte liegen noch keine Messwerte vor.")
        return

    latest = latest_by_device(filtered, devices, safe_mode)

    device = st.session_state.get("selected_device")
    if device not in devices:
        device = devices[0]
        st.session_state["selected_device"] = device
    locations = load_device_locations()
    name = device_name(device, locations)
    current = latest[device]

    st.markdown(
        f"<span class='bdc-loc'>:material/location_on: {html.escape(name)}</span>"
        f"<span class='bdc-meta'>ID {device} · Letzte Messung {fmt_time(current['dt'])} · "
        "Kacheln zeigen aktuelle 2-Minuten-Werte</span>",
        unsafe_allow_html=True,
    )

    if not current["values"]:
        st.info("Für diesen Standort liegen keine aktuellen Messwerte vor.")
        return

    metric = st.session_state.get("selected_metric")
    if metric not in current["values"]:
        metric = next(iter(current["values"]))
        st.session_state["selected_metric"] = metric

    cards_col, center_col = st.columns([1, 2.5], gap="medium")
    with cards_col:
        render_cards(
            current["values"],
            metric,
            today_totals(filtered, device, safe_mode),
            timer_html(safe_mode, auto_refresh),
            current["stale"],
        )
    with center_col:
        render_history(df, device, name, metric, safe_mode)
        render_map(devices, latest, locations)

    with st.expander("Letzte Messwerte (Tabelle)"):
        table_metrics = [
            m
            for m in ordered_metrics(filtered.columns)
            if pd.to_numeric(filtered[m], errors="coerce").notna().any()
        ]
        table = filtered[["dt_local", "device_id"] + table_metrics].sort_values("dt_local", ascending=False)
        table = table.rename(
            columns={
                "dt_local": "Zeit",
                "device_id": "Gerät",
                **{m: metric_axis_label(m) for m in table_metrics},
            }
        )
        st.dataframe(table, width="stretch", hide_index=True)


# Main layout: dashboard (cards | chart + map) on the left, BudiAI chat on the right.
main_col, chat_col = st.columns([3.3, 1.35], gap="medium")
with main_col:
    dashboard()
with chat_col:
    chat_panel(safe_mode)

st.html(
    "<div class='bdc-foot'><div class='bdc-foot-stripe'></div>"
    "BuDiChan · Lautern ist bunt – offene Daten für alle Menschen in der Stadt, "
    "egal woher sie kommen, wen sie lieben oder wie sie sich identifizieren.</div>"
)
