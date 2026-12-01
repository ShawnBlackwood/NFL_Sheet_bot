"""Bot 1 — Collector.

Downloads the raw datasets for every season in scope and saves them to data/raw/:
  * nflverse: schedules (Vegas spreads/totals/moneylines, weather, roof, rest),
    weekly player stats, weekly team stats, injury reports, snap counts, player IDs
  * Polymarket: live NFL game market prices (moneyline, spread, total, team total)

Efficiency: downloads run in parallel; completed seasons are only re-fetched once a
week (nflverse occasionally corrects old stats), while the current season, the
schedule and market prices are refreshed on every run.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from config import CURRENT_SEASON, RAW, SEASONS, SOURCES
from core.polymarket import SERIES, fetch_events, save_snapshot

STALE_AFTER = 7 * 24 * 3600  # seconds before a completed season is refreshed
session = requests.Session()
session.headers.update({"Accept-Encoding": "gzip", "User-Agent": "nfl-matchup-predictor/1.0"})


def fetch(url: str, attempts: int = 4) -> bytes | None:
    for i in range(attempts):
        try:
            r = session.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if i == attempts - 1:
                raise RuntimeError(f"Could not download {url}: {e}") from e
            time.sleep(2 ** (i + 1))


def needs_refresh(dest, season) -> bool:
    if season is None or season == CURRENT_SEASON or not dest.exists():
        return True
    return time.time() - dest.stat().st_mtime > STALE_AFTER


def looks_like_csv(content: bytes, dest) -> bool:
    """True when a fresh download has the same header as the copy on disk and is not much smaller."""
    if content[:1] == b"<" or b"," not in content[:2000]:
        return False
    with open(dest, "rb") as f:
        old_header = f.readline().strip()
    new_header = content.split(b"\n", 1)[0].strip()
    old_cols, new_cols = set(old_header.split(b",")), set(new_header.split(b","))
    if old_cols - new_cols:  # a column we rely on disappeared
        return False
    return len(content) >= 0.5 * dest.stat().st_size


def job(name, season, url):
    dest = RAW / (f"{name}_{season}.csv" if season else f"{name}.csv")
    if not needs_refresh(dest, season):
        return dest.name, "cached"
    content = fetch(url)
    if content is None:
        return dest.name, "not published"
    if dest.exists() and not looks_like_csv(content, dest):
        # A broken download (an error page, or a cut-off file) must not replace the good copy we have.
        print(f"Collector: {dest.name} download looked broken ({len(content)} bytes); keeping the previous copy")
        return dest.name, "cached"
    dest.write_bytes(content)
    return dest.name, f"{len(content) / 1e6:.1f} MB"


def collect_polymarket() -> int:
    """Open NFL game events with all their markets (paged; the API serves pages gzip-compressed)."""
    events = fetch_events(SERIES["nfl"], session)
    save_snapshot(RAW / "polymarket.json.gz", events)
    return len(events)


def run() -> dict:
    jobs = []
    for name, (template, per_season) in SOURCES.items():
        if per_season:
            jobs += [(name, s, template.format(season=s)) for s in SEASONS]
        else:
            jobs.append((name, None, template))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda j: job(*j), jobs))
    for fname, status in results:
        print(f"  {fname}: {status}")
    try:
        n = collect_polymarket()
        print(f"  polymarket: {n} open NFL events")
    except Exception as e:  # markets are a bonus; never block predictions on them
        # Never fall back to an older snapshot (restored from cache): stale prices would be
        # compared, logged and graded as if they were current.
        (RAW / "polymarket.json.gz").unlink(missing_ok=True)
        print(f"  polymarket: skipped, no prices this run ({e})")
    manifest = {"collected_at": datetime.now(timezone.utc).isoformat(), "files": dict(results)}
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Collector: {sum(s not in ('cached', 'not published') for _, s in results)} files downloaded, "
          f"{sum(s == 'cached' for _, s in results)} cached")
    return manifest


if __name__ == "__main__":
    run()
