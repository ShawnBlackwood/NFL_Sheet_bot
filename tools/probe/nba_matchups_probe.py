"""One-off check: can GitHub Actions reach stats.nba.com (defender matchup data)? Prints what each endpoint returns.
Run by .github/workflows/nba_matchups_probe.yml; nothing is saved."""
import json
import sys
from datetime import datetime, timedelta, timezone

import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
     "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com", "Accept": "application/json, text/plain, */*",
     "Accept-Language": "en-US,en;q=0.9", "x-nba-stats-origin": "stats", "x-nba-stats-token": "true"}


def get(name, url, **params):
    try:
        r = requests.get(url, params=params, headers=H, timeout=30)
        print(f"{name}: HTTP {r.status_code}, {len(r.content)} bytes")
        return r.json() if r.ok else None
    except Exception as e:  # noqa: BLE001
        print(f"{name}: {e.__class__.__name__}: {str(e)[:150]}")
        return None


ids = []
for back in range(1, 6):  # the latest day with finished games
    day = (datetime.now(timezone.utc) - timedelta(days=back)).strftime("%Y-%m-%d")
    sb = get(f"scoreboardv3 {day}", "https://stats.nba.com/stats/scoreboardv3", GameDate=day, LeagueID="00")
    if sb:
        ids = [g["gameId"] for g in sb.get("scoreboard", {}).get("games", []) if g.get("gameStatus") == 3]
        if ids:
            break
cdn = get("cdn schedule", "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json")
if not ids and cdn:
    now = datetime.now(timezone.utc)
    for d in cdn["leagueSchedule"]["gameDates"]:
        for g in d["games"]:
            if g.get("gameStatus") == 3 and g.get("gameDateTimeUTC", "") < now.isoformat():
                ids.append(g["gameId"])
    ids = ids[-3:]
print("finished game ids:", ids[:3])
if not ids:
    sys.exit("no game id found")
gid = ids[0]
get("cdn boxscore", f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json")
m = get("boxscorematchupsv3", "https://stats.nba.com/stats/boxscorematchupsv3", GameID=gid)
if m:
    home = m.get("boxScoreMatchups", {}).get("homeTeam", {})
    p = (home.get("players") or [{}])[0]
    rows = p.get("matchups", [])[:3]
    print("sample:", p.get("nameI"), json.dumps([{k: r.get("statistics", {}).get(k) for k in
                                                  ("matchupMinutes", "partialPossessions", "playerPoints", "matchupFieldGoalsAttempted")}
                                                 | {"defender": r.get("nameI")} for r in rows]))
    print("RESULT: matchup data reachable from GitHub Actions")
else:
    print("RESULT: matchup data NOT reachable from GitHub Actions")
