"""Collector: NHL schedule weeks -> box scores for every finished regular-season game, parsed and cached.

Source: the league's public API (api-web.nhle.com). Finished games are cached forever (the current season is
refreshed each run). Also saves the upcoming schedule and a Polymarket NHL snapshot (moneylines and totals;
Polymarket lists no NHL player props)."""
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from config import API, CURRENT_SEASON, RAW, SEASONS
from core.polymarket import SERIES, fetch_events, save_snapshot

ET = ZoneInfo("America/New_York")
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
DONE, TODO = ("OFF", "FINAL"), ("FUT", "PRE")


def get(url, tries=4):
    for i in range(tries):
        try:
            r = s.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def week(d: date) -> list[dict]:
    data = get(f"{API}/schedule/{d.isoformat()}") or {"gameWeek": []}
    return [g for day in data["gameWeek"] for g in day["games"] if g.get("gameType") == 2]


def et_date(utc: str) -> str:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(ET).date().isoformat()


def toi(x) -> float:
    try:
        m, sec = str(x).split(":")
        return int(m) + int(sec) / 60
    except (ValueError, AttributeError):
        return 0.0


def parse_box(g: dict) -> dict | None:
    d = get(f"{API}/gamecenter/{g['id']}/boxscore")
    if not d or "playerByGameStats" not in d:
        return None
    out = {"game_id": str(g["id"]), "start_utc": g["startTimeUTC"], "date": et_date(g["startTimeUTC"]),
           "last_period": (d.get("gameOutcome") or {}).get("lastPeriodType", "REG"), "teams": {}, "players": []}
    for side in ("awayTeam", "homeTeam"):
        t = d[side]
        out["teams"][t["abbrev"]] = {"home": side == "homeTeam", "score": t.get("score"), "sog": t.get("sog"),
                                     "name": (t.get("commonName") or {}).get("default", t["abbrev"])}
        pg = d["playerByGameStats"][side]
        for pos_group in ("forwards", "defense"):
            for p in pg.get(pos_group, []):
                out["players"].append({"player_id": str(p["playerId"]), "name": p["name"]["default"], "team": t["abbrev"],
                                       "pos": "D" if pos_group == "defense" else "F", "toi": toi(p.get("toi")),
                                       "goals": p.get("goals", 0), "ast": p.get("assists", 0), "pts": p.get("points", 0),
                                       "sog": p.get("sog", 0), "hits": p.get("hits", 0), "blk": p.get("blockedShots", 0)})
        for p in pg.get("goalies", []):
            if toi(p.get("toi")) > 0:
                out["players"].append({"player_id": str(p["playerId"]), "name": p["name"]["default"], "team": t["abbrev"],
                                       "pos": "G", "toi": toi(p.get("toi")), "saves": p.get("saves", 0),
                                       "shots_against": p.get("shotsAgainst", 0), "goals_against": p.get("goalsAgainst", 0),
                                       "starter": bool(p.get("starter"))})
    return out


def collect_games():
    cache = RAW / "games.json.gz"
    games = json.load(gzip.open(cache, "rt")) if cache.exists() else {}
    today = datetime.now(ET).date()
    sched = {}
    for season, (a, b) in SEASONS.items():
        if season != CURRENT_SEASON and sum(g["season"] == season for g in games.values()) > 800:
            continue  # a finished season already cached
        d, last = date.fromisoformat(a), min(date.fromisoformat(b), today + timedelta(days=4))
        starts = []
        while d <= last:
            starts.append(d)
            d += timedelta(days=7)
        with ThreadPoolExecutor(6) as pool:
            for wk in pool.map(week, starts):
                for g in wk:
                    sched[str(g["id"])] = {**g, "_season": season}
    fresh = [g for k, g in sched.items() if g["gameState"] in DONE and k not in games]
    with ThreadPoolExecutor(8) as pool:
        boxes = list(pool.map(parse_box, fresh))
    for g, b in zip(fresh, boxes):
        if b:
            games[b["game_id"]] = {**b, "season": g["_season"]}
    with gzip.open(cache, "wt") as f:
        json.dump(games, f)
    upcoming = []
    for k, g in sched.items():
        if g["gameState"] in TODO and et_date(g["startTimeUTC"]) >= today.isoformat():
            upcoming.append({"game_id": k, "start_utc": g["startTimeUTC"], "date": et_date(g["startTimeUTC"]),
                             "season": g["_season"],
                             "teams": {g[sd]["abbrev"]: {"home": sd == "homeTeam",
                                                        "name": (g[sd].get("commonName") or {}).get("default", "")}
                                       for sd in ("awayTeam", "homeTeam")}})
    (RAW / "upcoming.json").write_text(json.dumps(upcoming))
    print(f"Collector: {len(games)} finished games cached ({len(fresh)} new), {len(upcoming)} upcoming")


def collect_polymarket():
    events = fetch_events(SERIES["nhl"], s)
    save_snapshot(RAW / "polymarket.json.gz", events)
    print(f"Collector: {len(events)} open Polymarket NHL events")


INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"


def injury_key(name: str) -> str:
    """'Leo Carlsson' and 'L. Carlsson' both become 'l carlsson' (the NHL feed gives first initials)."""
    import unicodedata
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().replace(".", " ").split()
    return f"{n[0][0]} {n[-1]}" if len(n) >= 2 else " ".join(n)


def collect_injuries():
    """ESPN's NHL injury report: who is out, on injured reserve, suspended or day-to-day."""
    try:
        d = get(INJURIES_URL)
        rows = [{"name": i["athlete"]["displayName"], "key": injury_key(i["athlete"]["displayName"]), "team": t.get("displayName", ""),
                 "status": i.get("status", ""), "comment": i.get("shortComment", ""), "date": i.get("date", "")}
                for t in (d or {}).get("injuries", []) for i in t.get("injuries", [])]
    except Exception as e:  # noqa: BLE001 - the injury report is optional; projections still run without it
        print(f"Collector: injury report not available ({e})")
        return
    (RAW / "injuries.json").write_text(json.dumps(rows))
    print(f"Collector: {len(rows)} players on the NHL injury report")


if __name__ == "__main__":
    collect_games()
    collect_polymarket()
    collect_injuries()
