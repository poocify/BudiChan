import os
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from db import get_conn, init_db

BERLIN_TZ = ZoneInfo("Europe/Berlin")
API_BASE_URL = os.getenv(
    "API_BASE_URL", "https://42hack-ttn.yiluo-stratergy.com/api/v1"
).rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()
# How often to poll /latest (the newest 2-minute recording, a few KB).
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
# Days fetched with /day when the database is empty.
BACKFILL_DAYS = int(os.getenv("BACKFILL_DAYS", "7"))
# Length of one recording (the LoRa broadcast interval).
SLOT = timedelta(minutes=2)

# Units as documented in the API guide; unknown sensors are stored without a unit.
SENSOR_UNITS = {
    "temperature": "°C",
    "pm2_5": "µg/m³",
    "pm10": "µg/m³",
    "max_speed": "m/s",
    "interval_min": "min",
}


def build_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def fetch(path: str, params: dict | None = None) -> dict:
    """GET an API endpoint -> {slot_ts: [device, ...]} (empty dict if no data)."""
    resp = requests.get(
        f"{API_BASE_URL}/{path}",
        headers=build_headers(),
        params=params,
        timeout=30,
    )
    if resp.status_code != 200:
        try:
            err = (resp.json() or {}).get("error") or {}
        except ValueError:
            err = {}
        raise RuntimeError(
            f"HTTP {resp.status_code} {err.get('code', '')}: "
            f"{err.get('message') or resp.text[:200]}"
        )
    body = resp.json()
    return body if isinstance(body, dict) else {}


def iter_devices(body: dict):
    """Yield (slot_ts, device_id, location, sensors) for every device entry of a response."""
    for slot_ts, devices in body.items():
        if not isinstance(devices, list):
            continue
        for device in devices:
            if not isinstance(device, dict) or device.get("id") is None:
                continue
            sensors = device.get("sensors")
            yield (
                str(slot_ts),
                str(device["id"]),
                device.get("location"),
                sensors if isinstance(sensors, dict) else {},
            )


def split_value(val) -> tuple[float | None, str | None]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val), None
    return None, (None if val is None else str(val))


def save_location(conn, device_id: str, location, now_txt: str) -> None:
    if not isinstance(location, dict):
        return
    coords = location.get("coordinates")
    coords = coords if isinstance(coords, dict) else {}
    conn.execute(
        """
        INSERT INTO devices (device_id, name, lat, lon, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(device_id) DO UPDATE SET
            name = excluded.name,
            lat = excluded.lat,
            lon = excluded.lon,
            updated_at = excluded.updated_at
        """,
        (device_id, location.get("name"), coords.get("latitude"), coords.get("longitude"), now_txt),
    )


def save_recordings(body: dict) -> int:
    """Upsert /latest or /day recordings into api_readings. Returns the number of new or changed values."""
    now_txt = datetime.now(BERLIN_TZ).isoformat(timespec="seconds")
    changed = 0
    with get_conn() as conn:
        for slot_ts, device_id, location, sensors in iter_devices(body):
            save_location(conn, device_id, location, now_txt)
            for metric, val in sensors.items():
                num_val, text_val = split_value(val)
                cur = conn.execute(
                    """
                    INSERT INTO api_readings (
                        device_id, metric, ts, value, value_text, unit, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(device_id, metric, ts) DO UPDATE SET
                        value = excluded.value,
                        value_text = excluded.value_text,
                        unit = excluded.unit,
                        ingested_at = excluded.ingested_at
                    WHERE api_readings.value IS NOT excluded.value
                       OR api_readings.value_text IS NOT excluded.value_text
                    """,
                    (
                        device_id,
                        str(metric),
                        slot_ts,
                        num_val,
                        text_val,
                        SENSOR_UNITS.get(str(metric), ""),
                        now_txt,
                    ),
                )
                changed += max(cur.rowcount, 0)
        conn.commit()
    return changed


def newest_stored_slot() -> datetime | None:
    with get_conn() as conn:
        row = conn.execute("SELECT MAX(ts) AS ts FROM api_readings").fetchone()
    if row and row["ts"]:
        try:
            return datetime.fromisoformat(row["ts"])
        except ValueError:
            return None
    return None


def backfill(first: date, last: date) -> int:
    """Fetch every day from `first` to `last` (inclusive) with GET /day (about 500 KB per day)."""
    changed = 0
    day = first
    while day <= last:
        changed += save_recordings(fetch("day", {"date": day.isoformat()}))
        day += timedelta(days=1)
    return changed


def sync_once() -> int:
    """Poll /latest. Use /day only to backfill an empty database or to close a gap."""
    latest = fetch("latest")
    if not latest:
        return 0
    latest_slot = max(datetime.fromisoformat(ts) for ts in latest)
    latest_day = latest_slot.astimezone(BERLIN_TZ).date()

    changed = 0
    stored = newest_stored_slot()
    if stored is None:
        changed += backfill(latest_day - timedelta(days=BACKFILL_DAYS), latest_day)
    elif latest_slot - stored > SLOT:
        # At least one recording was missed (worker offline, network error, ...).
        changed += backfill(stored.astimezone(BERLIN_TZ).date(), latest_day)
    changed += save_recordings(latest)
    return changed


def main() -> None:
    init_db()
    print(f"Polling {API_BASE_URL}/latest every {POLL_INTERVAL}s (/day only for backfill and gaps) ...")
    while True:
        now = datetime.now(BERLIN_TZ)
        try:
            changed = sync_once()
            print(
                f"[{now:%Y-%m-%d %H:%M:%S}] Synced {changed} new/updated value(s) "
                f"(newest slot: {newest_stored_slot()})."
            )
        except Exception as exc:
            print(f"[{now:%Y-%m-%d %H:%M:%S}] Sync error: {exc}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
