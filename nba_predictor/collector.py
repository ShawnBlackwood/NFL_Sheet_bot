"""Collector: ESPN schedule days -> box scores for every finished game, parsed and cached.

Per game we keep one row per player (minutes, points, rebounds, assists, threes, steals, blocks,
turnovers, starter flag, DNP reason), the final score, DraftKings spread/total, and for upcoming
games the schedule. Finished games are cached forever; the current season is refreshed each run.
Also saves the injury report and a Polymarket NBA snapshot.
"""
import gzip
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from config import CURRENT_SEASON, ESPN, POLYMARKET_EVENTS, POLYMARKET_SERIES, RAW, SEASONS

ET = ZoneInfo("America/New_York")
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})


def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = s.get(url, params=params, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def days(start: str, end: str):
    d, last = date.fromisoformat(start), date.fromisoformat(end)
    while d <= last:
        yield d
        d += timedelta(days=1)


def schedule_day(d: date) -> list[dict]:
    data = get(f"{ESPN}/scoreboard", {"dates": d.strftime("%Y%m%d"), "limit": 100}) or {"events": []}
    return [{"game_id": e["id"], "start_utc": e["date"], "completed": e["status"]["type"]["completed"],
             "season_type": e["season"]["type"], "season": e["season"]["year"]} for e in data["events"]]


def num(x, default=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def parse_box(game_id: str) -> dict | None:
    d = get(f"{ESPN}/summary", {"event": game_id})
    if not d or "boxscore" not in d or not d["boxscore"].get("players"):
        return None
    comp = d["header"]["competitions"][0]
    teams = {c["team"]["id"]: {"abbr": c["team"]["abbreviation"], "home": c["homeAway"] == "home",
                               "score": num(c.get("score"), None)} for c in comp["competitors"]}
    odds = next((o for o in d.get("pickcenter", []) if o.get("overUnder") is not None), None) or {}
    out = {"game_id": game_id, "start_utc": comp["date"], "teams": teams,
           "spread": odds.get("spread"), "details": odds.get("details"), "total": odds.get("overUnder"),
           "players": []}
    for t in d["boxscore"]["players"]:
        tid = t["team"]["id"]
        stats = t["statistics"][0]
        labels = stats["labels"]
        for a in stats["athletes"]:
            if not a.get("athlete", {}).get("id"):
                continue  # placeholder rows without a player id
            row = {"player_id": a["athlete"]["id"], "name": a["athlete"].get("displayName", ""), "team": tid,
                   "starter": bool(a.get("starter")), "dnp": bool(a.get("didNotPlay")),
                   "reason": a.get("reason") or ""}
            if a.get("stats"):
                v = dict(zip(labels, a["stats"]))
                made = lambda k: num(str(v.get(k, "0-0")).split("-")[0])  # noqa: E731
                row.update(min=num(v.get("MIN")), pts=num(v.get("PTS")), reb=num(v.get("REB")), ast=num(v.get("AST")),
                           tpm=made("3PT"), fgm=made("FG"), fga=num(str(v.get("FG", "0-0")).split("-")[1]),
                           fta=num(str(v.get("FT", "0-0")).split("-")[1]), stl=num(v.get("STL")),
                           blk=num(v.get("BLK")), tov=num(v.get("TO")), pf=num(v.get("PF")))
            out["players"].append(row)
    return out


def collect_games():
    cache = RAW / "games.json.gz"
    games = json.load(gzip.open(cache, "rt")) if cache.exists() else {}
    schedule = []
    today = datetime.now(ET).date()
    for season, (a, b) in SEASONS.items():
        last = min(date.fromisoformat(b), today + timedelta(days=3))
        want = [d for d in days(a, last.isoformat())]
        if season != CURRENT_SEASON:
            have = {g["date"] for g in games.values() if g["season"] == season}
            want = [d for d in want if d.isoformat() not in have] if have else want
            if have and len(have) > 100:
                continue  # a finished season already cached
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(schedule_day, want))
        for d, evs in zip(want, res):
            for e in evs:
                schedule.append({**e, "date": d.isoformat()})
    fresh = [e for e in schedule if e["completed"] and e["season_type"] in (2, 3) and e["game_id"] not in games]
    with ThreadPoolExecutor(8) as pool:
        boxes = list(pool.map(lambda e: parse_box(e["game_id"]), fresh))
    for e, b in zip(fresh, boxes):
        if b:
            games[e["game_id"]] = {**b, "date": datetime.fromisoformat(b["start_utc"].replace("Z", "+00:00"))
                                   .astimezone(ET).date().isoformat(), "season": e["season"]}
    with gzip.open(cache, "wt") as f:
        json.dump(games, f)
    # Upcoming games (with DraftKings lines where posted).
    upcoming = []
    for e in schedule:
        # Postponed games from earlier seasons never complete; only today onward is "upcoming".
        if not e["completed"] and e["season_type"] in (2, 3) and e["date"] >= today.isoformat():
            b = parse_upcoming(e["game_id"])
            if b:
                upcoming.append({**b, "date": e["date"], "season": e["season"]})
    (RAW / "upcoming.json").write_text(json.dumps(upcoming))
    print(f"Collector: {len(games)} finished games cached ({len(fresh)} new), {len(upcoming)} upcoming")


def parse_upcoming(game_id):
    d = get(f"{ESPN}/summary", {"event": game_id})
    if not d:
        return None
    comp = d["header"]["competitions"][0]
    teams = {c["team"]["id"]: {"abbr": c["team"]["abbreviation"], "home": c["homeAway"] == "home"}
             for c in comp["competitors"]}
    odds = next((o for o in d.get("pickcenter", []) if o.get("overUnder") is not None), None) or {}
    return {"game_id": game_id, "start_utc": comp["date"], "teams": teams, "spread": odds.get("spread"),
            "details": odds.get("details"), "total": odds.get("overUnder")}


def collect_injuries():
    d = get(f"{ESPN}/injuries") or {"injuries": []}
    def pid(i):  # the athlete id is in the player-card link: .../player/_/id/3146557/name
        for l in i["athlete"].get("links", []):
            m = re.search(r"/id/(\d+)", l.get("href", ""))
            if m:
                return m.group(1)
        return str(i["athlete"].get("id", ""))
    rows = [{"team_name": t["displayName"], "player_id": pid(i), "name": i["athlete"]["displayName"],
             "status": i.get("status"), "detail": (i.get("shortComment") or "")[:140], "date": i.get("date")}
            for t in d["injuries"] for i in t["injuries"]]
    (RAW / "injuries.json").write_text(json.dumps(rows))
    print(f"Collector: {len(rows)} injury-report entries")


def collect_polymarket():
    events, offset = [], 0
    while True:
        page = get(POLYMARKET_EVENTS, {"series_id": POLYMARKET_SERIES, "closed": "false", "limit": 50, "offset": offset})
        events += page or []
        if not page or len(page) < 50:
            break
        offset += 50
    with gzip.open(RAW / "polymarket.json.gz", "wt") as f:
        json.dump({"fetched_at": datetime.now(timezone.utc).isoformat(), "events": events}, f)
    print(f"Collector: {len(events)} open Polymarket NBA events")


if __name__ == "__main__":
    collect_games()
    collect_injuries()
    collect_polymarket()
