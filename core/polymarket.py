"""Polymarket helpers shared by every sport (moved from nfl_predictor/markets.py and bot_collector.py)."""
import gzip
import json
import re
import unicodedata
from datetime import datetime, timezone

import requests

GAMMA_EVENTS = "https://gamma-api.polymarket.com/events"
MAX_PRICE_AGE_HOURS = 3  # older snapshots are ignored: their prices are no longer real
# Polymarket series ids by league (gamma-api /sports)
SERIES = {"nfl": 12185, "nba": 10345, "nhl": 10346, "mlb": 3, "wnba": 10105}


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s).strip().replace("  ", " ")


def fetch_events(series_id: int, session=None) -> list:
    """Open events with all their markets (paged; the API serves pages gzip-compressed)."""
    s = session or requests.Session()
    s.headers.setdefault("Accept-Encoding", "gzip")
    s.headers.setdefault("User-Agent", "sports-predictor/1.0")
    events, offset = [], 0
    while True:
        r = s.get(GAMMA_EVENTS, params={"series_id": series_id, "closed": "false", "limit": 50, "offset": offset},
                  timeout=60)
        r.raise_for_status()
        page = r.json()
        events += page
        if len(page) < 50:
            return events
        offset += 50


def save_snapshot(path, events) -> None:
    snapshot = {"fetched_at": datetime.now(timezone.utc).isoformat(), "events": events}
    with gzip.open(path, "wt") as f:
        json.dump(snapshot, f)


def load_snapshot(path):
    """(fetched_at, events) from the latest snapshot, or (None, []) if it is missing or stale."""
    if not path.exists():
        return None, []
    snap = json.load(gzip.open(path, "rt"))
    age = datetime.now(timezone.utc) - datetime.fromisoformat(snap["fetched_at"])
    if age.total_seconds() > MAX_PRICE_AGE_HOURS * 3600:
        print(f"Markets: Polymarket snapshot is {age.total_seconds() / 3600:.1f} hours old; ignoring its prices")
        return snap["fetched_at"], []
    return snap["fetched_at"], snap["events"]
