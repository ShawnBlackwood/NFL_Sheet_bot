"""Collector: ESPN scoreboards (every Division I game, one call per day) -> finished games with their per-period scores, the
upcoming schedule, and a Polymarket snapshot, for men's and women's college basketball."""
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from config import CURRENT_SEASON, ESPN, HORIZON_DAYS, LEAGUES, RAW, SEASONS
from core.polymarket import fetch_events, save_snapshot

ET = ZoneInfo("America/New_York")
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})


def get(url, params, tries=4):
    for i in range(tries):
        try:
            r = s.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def parse_event(e, periods):
    c = e["competitions"][0]
    if len(c["competitors"]) != 2:
        return None
    teams = {}
    for t in c["competitors"]:
        ls = [int(float(x.get("value", 0))) for x in t.get("linescores", [])]
        teams[t["homeAway"]] = {"id": t["team"]["id"], "abbr": t["team"].get("abbreviation", ""), "name": t["team"].get("displayName", ""),
                                "score": int(t["score"]) if str(t.get("score", "")).isdigit() else None, "lines": ls,
                                "rank": (t.get("curatedRank") or {}).get("current", 99)}
    if set(teams) != {"home", "away"}:
        return None
    st = c["status"]["type"]
    return {"game_id": e["id"], "start_utc": e["date"], "date": datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(ET).date().isoformat(),
            "neutral": bool(c.get("neutralSite")), "conf": bool(c.get("conferenceCompetition")), "completed": bool(st["completed"]),
            "state": st.get("state"), "home": teams["home"], "away": teams["away"]}


def day(args):
    league, d = args
    data = get(f"{ESPN}/{LEAGUES[league]['espn']}/scoreboard", {"dates": d.strftime("%Y%m%d"), "groups": 50, "limit": 400})
    return [g for g in (parse_event(e, LEAGUES[league]["periods"]) for e in data.get("events", [])) if g]


def collect_league(league):
    cache = RAW / f"games_{league}.json.gz"
    games = json.load(gzip.open(cache, "rt")) if cache.exists() else {}
    P = LEAGUES[league]["periods"]
    today = datetime.now(ET).date()
    want = []
    for season, (a, b) in SEASONS.items():
        a, b = date.fromisoformat(a), min(date.fromisoformat(b), today + timedelta(days=HORIZON_DAYS))
        have = {g["date"] for g in games.values() if g["season"] == season}
        if season != CURRENT_SEASON and len(have) > 100:
            continue  # a finished season already cached
        d = a
        while d <= b:
            if season == CURRENT_SEASON or d.isoformat() not in have:
                want.append((league, d))
            d += timedelta(days=1)
    upcoming = []
    with ThreadPoolExecutor(8) as pool:
        for (_, d), evs in zip(want, pool.map(day, want)):
            for g in evs:
                season = next(k for k, (a, b) in SEASONS.items() if a <= d.isoformat() <= b)
                if g["completed"] and all(len(g[x]["lines"]) >= P for x in ("home", "away")) and g["home"]["score"] is not None:
                    games[g["game_id"]] = {**g, "season": season}
                elif not g["completed"] and g["state"] == "pre" and d >= today:
                    upcoming.append({**g, "season": season})
    with gzip.open(cache, "wt") as f:
        json.dump(games, f)
    (RAW / f"upcoming_{league}.json").write_text(json.dumps(upcoming))
    events = fetch_events(LEAGUES[league]["series"], s)
    save_snapshot(RAW / f"polymarket_{league}.json.gz", events)
    print(f"Collector {league}: {len(games)} finished games cached, {len(upcoming)} upcoming, {len(events)} Polymarket events")


def collect_all():
    for league in LEAGUES:
        collect_league(league)


if __name__ == "__main__":
    collect_all()
