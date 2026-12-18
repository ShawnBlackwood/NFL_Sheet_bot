"""Every game in the configured leagues from the MLB Stats API schedule (one request per month per sport), plus each finished game's
starting pitchers and their lines from its box score (fetched once). Kept in the model memory (games.csv.gz); each run refetches the
last 10 days and the next HORIZON_DAYS."""
import concurrent.futures as cf
import datetime as dt
import time

import pandas as pd
import requests

from config import API, GAME_TYPES, HISTORY_START, HORIZON_DAYS, LEAGUES, MEMORY, SPORTS

FILE = MEMORY / "games.csv.gz"
COLS = ["id", "sport", "league", "season", "date", "state", "status", "game_type", "home", "away", "home_id", "away_id",
        "hs", "as_", "h5", "a5", "innings", "home_sp", "away_sp", "home_sp_id", "away_sp_id", "home_sp_ip", "home_sp_r",
        "away_sp_ip", "away_sp_r", "box"]


def get(url, params=None, tries=4):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if 400 <= r.status_code < 500 and r.status_code != 429:
                return {}  # permanent (404 and the like): retrying will not help; {} tells it apart from a network failure
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt < tries - 1:
                time.sleep(1 + 2 * attempt)
    return None


_team_league = {}
_failed_lookups = set()
BOX_TRIES = 3  # a final game whose box score is still unusable after this many runs is not asked for again


def team_league(sport, season):
    key = (sport, season)
    if key not in _team_league:
        j = get(f"{API}/teams", {"sportId": sport, "season": season})
        if not j:
            _failed_lookups.add(key)
            return {}  # failed lookup: not cached, so the next game of this season tries again
        _failed_lookups.discard(key)
        _team_league[key] = {t["id"]: (t.get("league") or {}).get("id") for t in j.get("teams", [])}
    return _team_league[key]


def ip(v):
    """'6.2' innings -> 6.667"""
    try:
        whole, _, frac = str(v).partition(".")
        return int(whole) + int(frac or 0) / 3
    except ValueError:
        return None


def parse(g, sport):
    if g.get("gameType") not in GAME_TYPES:
        return None
    season = int(g.get("season", 0) or 0)
    h, a = g["teams"]["home"], g["teams"]["away"]
    tl = team_league(sport, season)
    lg = tl.get(h["team"]["id"]) or tl.get(a["team"]["id"])
    if lg not in LEAGUES:
        return None
    ls = g.get("linescore") or {}
    inn = ls.get("innings") or []
    h5 = sum((i.get("home") or {}).get("runs") or 0 for i in inn[:5]) if len(inn) >= 5 else None
    a5 = sum((i.get("away") or {}).get("runs") or 0 for i in inn[:5]) if len(inn) >= 5 else None
    hp, ap = h.get("probablePitcher") or {}, a.get("probablePitcher") or {}
    return dict(id=str(g["gamePk"]), sport=SPORTS[sport], league=lg, season=season, date=g["gameDate"],
                state=g["status"]["abstractGameState"], status=g["status"]["detailedState"], game_type=g["gameType"],
                home=h["team"]["name"], away=a["team"]["name"], home_id=h["team"]["id"], away_id=a["team"]["id"],
                hs=h.get("score"), as_=a.get("score"), h5=h5, a5=a5, innings=len(inn) or None,
                home_sp=hp.get("fullName"), away_sp=ap.get("fullName"), home_sp_id=hp.get("id"), away_sp_id=ap.get("id"))


def months(start, end):
    d = start.replace(day=1)
    while d <= end:
        nxt = (d + dt.timedelta(days=32)).replace(day=1)
        yield max(d, start), min(nxt - dt.timedelta(days=1), end)
        d = nxt


def box(pk):
    """The starters' lines; None when the request failed (network: not counted as a try), False when the box score came back
    unusable (counted, given up after BOX_TRIES runs)."""
    j = get(f"{API}/game/{pk}/boxscore")
    if j is None:
        return None
    try:
        return _box(j) or False
    except (KeyError, TypeError, AttributeError, IndexError):
        return False


def _box(j):
    if not j:
        return None
    out = {}
    for side in ("home", "away"):
        t = j["teams"][side]
        if not t.get("pitchers"):
            return None
        pid = t["pitchers"][0]
        st = t["players"].get(f"ID{pid}", {})
        pit = (st.get("stats") or {}).get("pitching") or {}
        if pit.get("inningsPitched") is None:
            return None  # no pitching line yet: not complete, asked for again next run
        out.update({f"{side}_sp": (st.get("person") or {}).get("fullName"), f"{side}_sp_id": pid,
                    f"{side}_sp_ip": ip(pit.get("inningsPitched")), f"{side}_sp_r": pit.get("runs")})
    return out


def collect():
    old = pd.read_csv(FILE, dtype={"id": str}) if FILE.exists() else pd.DataFrame(columns=COLS)
    today = dt.datetime.now(dt.timezone.utc).date()
    start = today - dt.timedelta(days=10) if len(old) else dt.date.fromisoformat(HISTORY_START)
    end = today + dt.timedelta(days=HORIZON_DAYS)
    jobs = [(s, a, b) for s in SPORTS for a, b in months(start, end)]
    rows = []
    for s, a, b in jobs:
        j = get(f"{API}/schedule", {"sportId": s, "startDate": a.isoformat(), "endDate": b.isoformat(),
                                    "hydrate": "probablePitcher,linescore"})
        for d in (j or {}).get("dates", []):
            for g in d.get("games") or []:
                try:
                    r = parse(g, s)
                except (KeyError, TypeError, AttributeError):
                    r = None  # malformed schedule entry: skip it, keep the rest
                if r:
                    rows.append(r)
    new = pd.DataFrame(rows, columns=COLS).drop_duplicates("id", keep="last")
    # keep box-score lines already fetched
    if len(old):
        keep = old.set_index("id")[["home_sp", "away_sp", "home_sp_id", "away_sp_id", "home_sp_ip", "home_sp_r",
                                    "away_sp_ip", "away_sp_r", "box"]]
        done = new.id.isin(keep.index[pd.to_numeric(keep.box, errors="coerce") == 1])
        for c in keep.columns:
            new.loc[done, c] = new.loc[done, "id"].map(keep[c]).values
    allm = pd.concat([old[~old.id.isin(new.id)], new]).drop_duplicates("id", keep="last").reset_index(drop=True)
    if _failed_lookups and not len(old):
        # a first backfill that could not map a season's teams would drop that season for good: save nothing, retry next run
        raise RuntimeError(f"team lookups failed for {sorted(_failed_lookups)}; backfill not saved")
    bx = pd.to_numeric(allm.box, errors="coerce").fillna(0)   # 1 = done, -n = n failed tries
    need = allm[(allm.state == "Final") & (bx != 1) & (bx > -BOX_TRIES)].id.tolist()
    with cf.ThreadPoolExecutor(16) as ex:
        for pk, b in zip(need, ex.map(box, need)):
            i = allm.index[allm.id == pk]
            if b:
                for k, v in b.items():
                    allm.loc[i, k] = v
                allm.loc[i, "box"] = 1
            elif b is False:
                allm.loc[i, "box"] = bx[i].values - 1
    allm = allm.sort_values(["date", "id"])
    allm.to_csv(FILE, index=False)
    print(f"Games: {len(allm)} stored, {len(new)} fetched this run, {len(need)} box scores requested")
    return allm


if __name__ == "__main__":
    collect()
