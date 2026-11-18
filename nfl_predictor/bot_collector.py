"""Bot 1 — Collector.

Downloads the raw datasets (schedules + betting lines + weather, weekly player
stats, weekly team stats, injury reports) for every season in scope and saves
them to data/raw/. Re-running simply refreshes the files.
"""
import json
import time
from datetime import datetime, timezone

import requests

from config import RAW, SEASONS, SOURCES


def download(url: str, dest, attempts: int = 4) -> bool:
    for i in range(attempts):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                print(f"  not published yet: {url}")
                return False
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except requests.RequestException as e:
            wait = 2 ** (i + 1)
            print(f"  attempt {i + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Could not download {url}")


def run() -> dict:
    manifest = {"collected_at": datetime.now(timezone.utc).isoformat(), "files": {}}
    for name, (template, per_season) in SOURCES.items():
        targets = [(s, template.format(season=s)) for s in SEASONS] if per_season else [(None, template)]
        for season, url in targets:
            dest = RAW / (f"{name}_{season}.csv" if season else f"{name}.csv")
            ok = download(url, dest)
            if ok:
                manifest["files"][dest.name] = dest.stat().st_size
                print(f"  ✓ {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Collector: {len(manifest['files'])} files refreshed")
    return manifest


if __name__ == "__main__":
    run()
