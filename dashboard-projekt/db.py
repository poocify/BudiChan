import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "telemetry.db"

# Fallback map coordinates for Kaiserslautern demo/presentation display.
# Coordinates reported by the API (stored in the `devices` table) take precedence;
# the names here are used as the display names when present.
DEVICE_LOCATIONS = {
    "4": {
        "name": "Kit 4 – 42 Kaiserslautern",
        "lat": 49.440346,
        "lon": 7.771338,
    },
    "3": {
        "name": "Universitätscampus, Kaiserslautern",
        "lat": 49.4241,
        "lon": 7.7531,
    },
}


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_readings (
                id INTEGER PRIMARY KEY,
                device_id TEXT NOT NULL,
                metric TEXT NOT NULL,
                ts TEXT NOT NULL,
                value REAL,
                value_text TEXT,
                unit TEXT,
                ingested_at TEXT,
                UNIQUE(device_id, metric, ts)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS devices (
                device_id TEXT PRIMARY KEY,
                name TEXT,
                lat REAL,
                lon REAL,
                updated_at TEXT
            )
            """
        )
        conn.commit()


def load_device_locations() -> dict[str, dict]:
    """Device name/coordinates for the map: API coordinates first, DEVICE_LOCATIONS as fallback."""
    locations = {dev_id: dict(loc) for dev_id, loc in DEVICE_LOCATIONS.items()}
    with get_conn() as conn:
        rows = conn.execute("SELECT device_id, name, lat, lon FROM devices").fetchall()
    for row in rows:
        if row["lat"] is None or row["lon"] is None:
            continue
        fallback = locations.get(row["device_id"], {})
        locations[row["device_id"]] = {
            "name": fallback.get("name") or row["name"] or f"Gerät {row['device_id']}",
            "lat": row["lat"],
            "lon": row["lon"],
        }
    return locations
