# BuDiChan

BuDiChan is a Streamlit dashboard for LoRa sensor kits in Kaiserslautern. Its motto is **"Lautern ist bunt"**: a dark theme in the colors of the Progress Pride flag, gender-neutral German wording, and data for everyone in the city. It shows the following on one page:

- the current values of a location as clickable cards, with a countdown to the next data update
- today's history of the selected parameter, one point per 2 minutes
- a map of the devices
- a raw data table
- **BudiAI**, a chatbot that answers questions about the live data and about Kaiserslautern

A background worker pulls the readings from the central **Data Center API** into a local SQLite database, and the dashboard reads from it. The dashboard shows two devices:
- **Kit 4** (42 Kaiserslautern)
- **ID 3** (University campus)

The UI is in **German**. Code, comments and this documentation are in English.

## Our own LLM: BudiAI-0.8B-Lautre

The chatbot is **not** a general-purpose AI service. It runs on **[BudiAI-0.8B-Lautre](https://huggingface.co/fliaght/BudiAI-0.8B-Lautre)**, a language model we fine-tuned ourselves, specifically for Kaiserslautern ("Lautern"). It is published on Hugging Face under the MIT license.

| | |
|---|---|
| **Purpose** | German assistant for Kaiserslautern. It interprets local traffic, pedestrian, temperature and air-quality readings, handles missing or stale data, and answers everyday local questions. |
| **Base model** | `unsloth/Qwen3.5-0.8B`, adapted with LoRA SFT (Unsloth + TRL) on one NVIDIA DGX Spark |
| **Training data** | 2,000 German Kaiserslautern dialogues plus 200 for validation ([SFT dataset](https://huggingface.co/datasets/fliaght/BudiAI-Lautre-SFT-DE-v2)) |
| **Result** | **92.0 %** of 200 held-out Lautern test dialogues judged as passing, vs. 19.0 % for the unadapted base model (model-judged by Qwen3.5-9B; see the [model card](https://huggingface.co/fliaght/BudiAI-0.8B-Lautre)) |
| **Limits** | 2048-token context, answers in German only, Kaiserslautern topics only. Local history knowledge is its weakest area (66.7 %). |

In the dashboard, the BudiAI panel shows this with the badge **"BudiAI-0.8B-Lautre · selbst trainiert · auf Hugging Face ↗"**, which links to the model page. See [BudiAI chatbot](#budiai-chatbot) for how the dashboard feeds the model live sensor data.

```
                     /latest every 30 s (newest 2-minute recording)
 Data Center API  ─────────────────────────────────────────────────►  api_ingest.py ──► telemetry.db
 (X-API-Key)      ─────────────────────────────────────────────────►                    ├─ api_readings (2-minute values)
                     /day only to backfill an empty DB or close a gap                   └─ devices      (name + coordinates)
                                                                                                  │
                                                                                                  ▼
                              BudiAI LLM API  ◄──── chat (question + live data) ────  app.py (Streamlit UI, e.g. port 9060)
                              (OpenAI-compatible)
```

## Project structure

```
dashboard-projekt/
├── app.py                    # Streamlit dashboard (UI + chatbot)
├── api_ingest.py             # Polling worker: API -> SQLite
├── db.py                     # SQLite connection, schema, device locations
├── lautern_facts.json        # Local Kaiserslautern facts for BudiAI (from its private training data) – NOT in git
├── assets/budiai_logo.svg    # BudiAI logo (chat header and avatar)
├── key.env                   # Worker configuration (API URL, API key, poll interval)
├── requirements.txt          # Python dependencies
├── .streamlit/
│   ├── config.toml           # Theme (dark, Pride colors) and toolbar settings
│   └── secrets.toml          # Chatbot API key etc. – NOT in git, create it yourself
├── telemetry.db              # Live SQLite database (WAL mode; -shm / -wal are its side files)
└── telemetry_backup.db       # Snapshot copy of an older database
```

## Requirements

- Python **3.10+** (tested with 3.12)
- Streamlit **1.67+**, installed via `requirements.txt`
- Network access to:
  - the Data Center API (for ingestion)
  - the BudiAI LLM API (for the chatbot)
  - the OpenStreetMap tile servers (for the map)

## Installation

```bash
cd dashboard-projekt

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or, using [uv](https://docs.astral.sh/uv/):

```bash
cd dashboard-projekt
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Configuration

### 1. Ingestion worker (`key.env`)

`api_ingest.py` reads its settings from environment variables. The file `dashboard-projekt/key.env` holds them:

```dotenv
API_BASE_URL=https://42hack-ttn.yiluo-stratergy.com/api/v1
API_KEY=<your-api-key>
POLL_INTERVAL_SECONDS=30
```

| Variable                | Default                                         | Description                                                    |
|-------------------------|-------------------------------------------------|----------------------------------------------------------------|
| `API_BASE_URL`          | `https://42hack-ttn.yiluo-stratergy.com/api/v1` | Base URL of the Data Center API (trailing `/` is stripped).    |
| `API_KEY`               | *(empty)*                                       | Sent as the `X-API-Key` header. Omitted if empty.              |
| `POLL_INTERVAL_SECONDS` | `30`                                            | Seconds between calls to `/latest`. A new recording comes every 2 minutes; the API guide says 30–60 s is plenty. |
| `BACKFILL_DAYS`         | `7`                                             | Days fetched with `/day` when the database is empty.           |

> **Important:** the worker does **not** load `key.env` automatically. You must export the variables into your shell before you start it:
>
> ```bash
> set -a; source key.env; set +a
> ```

`key.env` contains a secret, so keep it out of version control.

### 2. Chatbot (`.streamlit/secrets.toml`)

BudiAI uses an OpenAI-compatible chat completions API. Create `dashboard-projekt/.streamlit/secrets.toml` with this content:

```toml
[llm]
api_key = "<your-llm-api-key>"
base_url = "https://42hack-llm.yiluo-stratergy.com/v1"
model = "BudiAI-0.8B-Lautre"
```

- **Alternative:** set the environment variables `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` before starting Streamlit.
- **Git:** `.gitignore` excludes `secrets.toml`.
- **Missing config:** the chat panel shows a hint and the rest of the dashboard works normally.

### 3. Dashboard port and address (Streamlit)

Start Streamlit from inside `dashboard-projekt/`, so that it finds `.streamlit/config.toml`. You can set the port and bind address in any of the following ways. A higher entry in this list takes precedence over a lower one.

1. **Command-line flags**

   ```bash
   streamlit run app.py --server.port 9060 --server.address 0.0.0.0
   ```

2. **Environment variables**

   ```bash
   export STREAMLIT_SERVER_PORT=9060
   export STREAMLIT_SERVER_ADDRESS=0.0.0.0
   streamlit run app.py
   ```

3. **Config file**: add a `[server]` section to `dashboard-projekt/.streamlit/config.toml`:

   ```toml
   [server]
   port = 9060
   address = "0.0.0.0"
   headless = true          # don't try to open a browser on start
   ```

If you set nothing, Streamlit uses port `8501` on all interfaces.
- To keep the dashboard local to your machine, use `--server.address 127.0.0.1`.
- To make it reachable from your LAN, use `0.0.0.0`.

### 4. Theme (`.streamlit/config.toml`)

The `[theme]` section sets the base colors:

| Setting                    | Value     |
|----------------------------|-----------|
| Base                       | dark      |
| Background                 | `#100c18` (dark aubergine) |
| Cards and widgets          | `#1b1428` |
| Primary                    | `#b46bff` (violet) |
| Chart colors               | the Pride colors below |

`[client] toolbarMode = "viewer"` hides Streamlit's "Deploy" button. Restart Streamlit after you change this file.

The rest of the look is in `app.py` (`PRIDE`, `METRIC_COLORS`, `DEVICE_COLORS`, `PAGE_CSS`). It uses the colors of the Progress Pride flag, brightened a little for the dark background:

| Name      | Color     | Used for |
|-----------|-----------|----------|
| red       | `#ff5a6e` | Fahrzeuge card and chart |
| orange    | `#ff9f45` | Autos |
| yellow    | `#ffd84d` | Radfahrende |
| green     | `#3fd68a` | Zu Fuß Gehende |
| blue      | `#5b8cff` | Temperatur |
| violet    | `#b46bff` | Luftqualität card border, primary color |
| pink      | `#f7a8c4` | Höchstgeschwindigkeit, Kit 4 map marker, countdown seconds |
| light blue| `#5bcefa` | ID 3 map marker |
| brown     | `#c08457` | other parameters |

- Each card has a left border, icon and chart line in its own color.
- A Progress Pride stripe runs along the top of the page and above the footer.
- Rainbow gradients are used for the title, the `LIVE` chip, the countdown bar, the chat panel border, the BudiAI logo and the send button.
- The Luftqualität value keeps the official UBA class colors, because they carry meaning.

### 5. Values set in code

| Setting                         | Where                                   | Notes |
|---------------------------------|-----------------------------------------|-------|
| Devices on the dashboard        | `app.py` → `SHOWN_DEVICES`              | `["4", "3"]`. The first one is selected when the page opens. The worker still stores every device. |
| Dashboard refresh               | `app.py` → `REFRESH_SECONDS`            | `15`. Used when "Automatisch aktualisieren" is on. |
| Expected data interval          | `app.py` → `DATA_INTERVAL_SECONDS`      | `120`, used by the countdown bar. |
| Chart resolution                | `app.py` → `CHART_BUCKET_MINUTES`       | `2`: one point per 2-minute recording. A larger value, e.g. `15`, groups the recordings into blocks: counts are summed, measurements averaged, and speed is the maximum. |
| BudiAI data window              | `app.py` → `CONTEXT_WINDOW_MINUTES`     | `15`, because the model was trained on 15-minute windows. |
| Chart and map height            | `app.py` → `CONTENT_HEIGHT`             | `240` px. The card column and the chat panel are sized to match. |
| Hidden sensors                  | `app.py` → `HIDDEN_METRICS`             | `interval_min` (Sendeintervall) is not shown. |
| Metric labels, units, icons     | `app.py` → `METRICS`                    | German label, unit, decimals and Material icon per sensor, plus the card order. Unknown sensors are shown with their raw name. |
| Air quality classes             | `app.py` → `AQ_CLASSES`, `AQ_LIMITS`    | UBA air quality index, see below. |
| LLM limits                      | `app.py` → `LLM_CONTEXT_TOKENS`, `LLM_MAX_TOKENS` | `2048` (server context window) and `320` (answer budget; the server allows at most 1024). |
| Chat example questions          | `app.py` → `CHAT_SUGGESTIONS`           | Four questions taken from BudiAI's training data. |
| Rows loaded for cards and table | `app.py` → `LIMIT 5000`                 | The 5000 newest values of the shown devices. The chart and the totals always read all of today. |
| Device names and coordinates    | `db.py` → `DEVICE_LOCATIONS`            | Display names, and fallback positions. Coordinates from the API (`devices` table) take precedence. |
| Database file                   | `db.py` → `DB_PATH`                     | `telemetry.db` next to `db.py`. It is created on first start. |

## Running

Run the worker and the dashboard as two separate processes, each from inside `dashboard-projekt/` with the venv activated.

**Terminal 1: ingestion worker**

```bash
cd dashboard-projekt
source .venv/bin/activate
set -a; source key.env; set +a
python -u api_ingest.py
```

**Terminal 2: dashboard**

```bash
cd dashboard-projekt
source .venv/bin/activate
streamlit run app.py --server.port 9060 --server.address 0.0.0.0 --server.headless true
```

Then open <http://localhost:9060>.

To run both processes in the background with log files:

```bash
cd dashboard-projekt
set -a; source key.env; set +a
nohup .venv/bin/python -u api_ingest.py > ingest.log 2>&1 &
nohup .venv/bin/streamlit run app.py --server.port 9060 --server.address 0.0.0.0 --server.headless true > streamlit.log 2>&1 &
```

You can run the dashboard without the worker. It then shows whatever is already in `telemetry.db`.

## How ingestion works

The API delivers one **recording** every 2 minutes, matching the LoRa broadcast.
- A recording holds one entry per device, with its `location` and `sensors`.
- A recording is only published once it is complete, about 100 seconds after its slot starts.
- Counts are per 2 minutes.

| Endpoint      | Returns                               | Size     | Used for                     |
|---------------|---------------------------------------|----------|------------------------------|
| `GET /latest` | the newest recording                  | a few KB | every `POLL_INTERVAL_SECONDS` |
| `GET /day`    | all recordings of one day (720/day)   | ~500 KB  | backfill and gaps only       |

1. **Every cycle**, the worker upserts the `/latest` recording into `api_readings`, one row per device, sensor and recording.
2. **Empty database**: it first backfills `BACKFILL_DAYS` days with `GET /day?date=YYYY-MM-DD`.
3. **After a gap** (the newest stored recording is more than 2 minutes older than `/latest`, e.g. after the worker was stopped): it re-fetches every day from the newest stored recording up to today with `/day`.
4. **Device locations** (name and coordinates) are upserted into the `devices` table and used for the map.

All timestamps are stored as the API delivers them: German local time with its UTC offset, e.g. `2026-11-28T19:14:00+01:00`. A device that sent nothing in a slot is missing from that recording. This happens with Kit 4, for example.

## Dashboard

**Layout.**
- **Desktop:** three columns. On the left the parameter cards, in the middle the chart above the map, on the right BudiAI. All three columns end at the same line.
- **Phones (≤ 640 px):** the columns stack in the order location and cards, chart, map, table, chat. The cards form a 2-column grid.

**Features:**
- **Header**: the name "BuDiChan" in rainbow colors, the motto "Lautern ist bunt", and a `LIVE` chip when auto-refresh is on (a `DEMO` chip in demo mode).
  - The **Einstellungen** button on the right opens Demo-Modus, Automatisch aktualisieren (every 15 s) and the device filter.
- **Standort** (selected location): Kit 4 is selected when the page opens.
  - Click a map marker to switch.
  - The marker's popup lists all current values.
- **Card panel**, showing the current 2-minute values of the selected location.
  - A **countdown bar** on top shows when the next recording is expected: the arrival time of the newest recording plus 120 s. The seconds and the bar tick in the browser between refreshes.
  - Every parameter the device has ever reported gets a card. If the newest recording has no value for a parameter, the card shows the last stored value and marks it "zuletzt HH:MM". For example, "Höchstgeschwindigkeit" is only sent when a vehicle was measured. The map popup marks such values with the time in brackets.
  - Fahrzeuge, Autos, Radfahrende and Zu Fuß Gehende also show **"Heute gesamt"**, the sum of all of today's 2-minute recordings.
  - PM2,5 and PM10 are combined into one **Luftqualität** card, shown in the class color.
  - Click a card to select that parameter. The selected card glows in its own color.
- **Heutiger Verlauf** (today's history): a chart of the selected parameter for the selected location.
  - It covers 00:00 to 24:00 German time, with one point per 2-minute recording.
  - Counts are shown "pro 2 min".
  - For Luftqualität, the chart shows the class over the day as colored steps.
- **Unsere Messstellen** (map): a dark OpenStreetMap map with one marker per device, each in its own color.
  - The markers sit low enough that a popup never hides the other marker.
- **Letzte Messwerte** (table): recent raw 2-minute readings, including PM2,5 and PM10.
- **Demo-Modus**: built-in simulated readings instead of the database, for demos without network access.
- **Refreshing**: only the dashboard part of the page is refreshed (a Streamlit fragment). Clicks and chat messages respond immediately.
- **Footer**: "Lautern ist bunt – offene Daten für alle Menschen in der Stadt, egal woher sie kommen, wen sie lieben oder wie sie sich identifizieren."

**Inclusive wording.** The UI uses gender-neutral German, following the terms of the German road traffic regulations (StVO): "Zu Fuß Gehende" instead of "Fußgänger", and "Radfahrende" instead of "Fahrräder". BudiAI greets everyone with "Hier sind alle Fragen willkommen, egal wer du bist". The keys inside the chatbot's `Kontext` JSON (for example `Fußgänger`) and the system prompt stay as they were in training, so BudiAI's own answers can still use those words.

Numbers and dates use German formatting: `9,0 °C`, `28.11.2026 19:00`.

## BudiAI chatbot

BudiAI runs on our own model **[BudiAI-0.8B-Lautre](https://huggingface.co/fliaght/BudiAI-0.8B-Lautre)** (see [above](#our-own-llm-budiai-08b-lautre)). The chatbot is built around that model's training format and limits.

| Constraint (measured on the server)     | How the dashboard handles it |
|-----------------------------------------|------------------------------|
| No function calling (`tools` → HTTP 400) | The app decides which live data a question needs and attaches it to the question. |
| Context window 2048 tokens (prompt + answer) | The answer budget is `LLM_MAX_TOKENS` = 320. Older chat messages are dropped until the prompt and the answer fit. |
| `max_tokens` ≤ 1024                      | The answer budget stays well below this. If an answer is cut off (`finish_reason = length`), it ends with "…" and the note says so. |
| Trained to answer only in German         | The fine-tuning system prompt is used unchanged (only the name is now "BudiAI"), so answers are German. |

**Live data on demand.** For each question, `plan_context()` looks for:
- a location: "Campus"/"Uni" → ID 3, "Kit 4"/"Bahnhof"/"Innenstadt" → Kit 4
- topics: traffic, pedestrians, air, temperature

If the question needs data, the app appends `Kontext: {…}` in the exact JSON format of the training data:
- the newest finished **15-minute window**, grouped from the 2-minute recordings, with Fahrzeuge, Fußgänger, PM2,5 and Außentemperatur
- for PM2,5 and temperature, a comparison with one hour earlier

Without a location in the question, it uses the location selected on the page.

**Local knowledge.** Questions without a data need get up to two matching facts from `lautern_facts.json` as `Ortsinformationen`, again as in training. The file holds 84 local facts, e.g. markets, the Betzenberg stadium, Barbarossa and the 2023 mobility survey. Under each answer, a small note shows which data was used.

`lautern_facts.json` is **not in git**, because it comes from the private training dataset. Without the file, BudiAI still works, but local-knowledge questions get no facts, and the model's answers to them are often wrong.

The four example questions at the top of the chat panel come from the training data:
- Wie sieht's bei uns mit dem Verkehr aus?
- Was fällt am PM2,5-Wert auf?
- Woher hat Lautern den Beinamen Barbarossastadt?
- Wer hat damals die Kaiserpfalz in Lautern bauen lassen?

**Limits.** It's a small model:
- Answers are short.
- It can misread comparisons. For example, it sometimes says "üblich" (usual) without having a baseline.
- Questions outside its training topics are answered unreliably.

## Air quality index (Luftqualität)

The dashboard uses the **Luftqualitätsindex (LQI)** of the German Umweltbundesamt (UBA), with PM2,5 and PM10. The values are hourly means in µg/m³ ([source](https://www.umweltbundesamt.de/themen/luft/luftqualitaet/der-luftqualitaetsindex-lqi)):

| Class         | PM2,5  | PM10   | Color     |
|---------------|--------|--------|-----------|
| Sehr gut      | 0–5    | 0–9    | `#50F0E6` |
| Gut           | 6–15   | 10–27  | `#50CCAA` |
| Mäßig         | 16–30  | 28–54  | `#F0E641` |
| Schlecht      | 31–50  | 55–90  | `#FF5050` |
| Sehr schlecht | > 50   | > 90   | `#960032` |

The worse of the two pollutants decides the class. Like the UBA, the dashboard classifies **60-minute means**, not single readings:
- The card uses the mean of the last 60 minutes.
- The chart uses a rolling 60-minute mean.

A single short spike therefore does not flip the class on its own. The index covers only fine dust. The UBA index also uses NO₂, O₃ and SO₂, which these sensors do not measure.

## Database schema

`db.init_db()` creates these tables if they don't exist:

```sql
-- One row per (device, sensor, 2-minute recording)
CREATE TABLE api_readings (
    id          INTEGER PRIMARY KEY,   -- local row id
    device_id   TEXT NOT NULL,
    metric      TEXT NOT NULL,
    ts          TEXT NOT NULL,         -- recording time (slot start), ISO 8601 with offset
    value       REAL,                  -- numeric value (NULL if non-numeric)
    value_text  TEXT,
    unit        TEXT,
    ingested_at TEXT,                  -- when the worker stored it (used by the countdown)
    UNIQUE(device_id, metric, ts)
);

-- Device location as reported by the API
CREATE TABLE devices (
    device_id  TEXT PRIMARY KEY,
    name       TEXT,
    lat        REAL,                   -- EPSG:4326
    lon        REAL,
    updated_at TEXT
);
```

The database file also contains three older tables: `readings`, `v1_readings` and `sync_state`. The current code doesn't use them.

To start with an empty database, stop both processes and delete `telemetry.db*`. On the next start, the worker recreates the file and backfills `BACKFILL_DAYS` days.

## Notes

- **The map** uses normal OpenStreetMap tiles, darkened with a CSS filter. The usual dark CARTO tiles now require an API key.
- **Custom CSS:** `st.html` cleans its HTML with DOMPurify. Two consequences:
  - A `<style>` block that contains a `<` character is dropped completely.
  - Inline SVG is removed. The logo is therefore embedded as an `<img>` data URI.
- **Units:** `max_speed` is a peak value in m/s, so it is shown as "Höchstgeschwindigkeit".
- **Streamlit menu:** the menu in the top-right corner belongs to Streamlit itself and stays in English.
