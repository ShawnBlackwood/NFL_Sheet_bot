"""Player prop lines from The Odds API (https://the-odds-api.com) for the NBA and NFL bots: the pick'em apps (PrizePicks,
Underdog, and on some plans DraftKings Pick6 / Betr) and, with ODDS_REGIONS=us,us_dfs, the sportsbooks too.

The NHL bot has its own copy (nhl_predictor/odds.py). The three bots share one API key and so one monthly credit allowance:
one credit per market per region per game. On the free plan (500 credits a month) there is not enough for all three
every day, so every fetch here is paced: it reads the credits left (the events list is free), works out a fair share for
today (credits left / days left in the month x this sport's share), and fetches only as many markets as fit, most useful
first. A paid plan simply lets every market through.

Lines are matched to the bot's projected players by name and game date, so no team-name table is needed.
"""
from __future__ import annotations

import calendar
import gzip
import json
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from core.polymarket import norm_name

ET = ZoneInfo("America/New_York")
HOST = "https://api.the-odds-api.com/v4/sports"
DFS = {"prizepicks": "PrizePicks", "underdog": "Underdog", "pick6": "DraftKings Pick6", "betr_us_dfs": "Betr",
       "parlayplay": "ParlayPlay", "dabble_au": "Dabble"}
REGIONS = os.environ.get("ODDS_REGIONS", "us_dfs")
# Apps whose lines are dropped everywhere (comma-separated keys, env PICKEM_SKIP; none by default).
SKIP_BOOKS = {b.strip() for b in os.environ.get("PICKEM_SKIP", "").split(",") if b.strip()}
# Apps the user doesn't play but keeps for comparison (display names): shown on the App Lines tabs after the other apps and as
# alternatives on the Daily Lineup, never used as a slip leg or as the Lineup's main pick.
COMPARE_ONLY = {"ParlayPlay"}
STALE_HOURS = 30


def configured() -> bool:
    return bool(os.environ.get("ODDS_API_KEY"))


def american_prob(price) -> float:
    price = float(price)
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def name_key(name: str):
    parts = norm_name(str(name)).split()
    return (parts[0][0], parts[-1]) if parts else ("", "")


def _days_left(now: datetime) -> int:
    return calendar.monthrange(now.year, now.month)[1] - now.day + 1


def budget(left: int | None, share: float, now: datetime | None = None, reserve: int = 25) -> int:
    """Credits this fetch may spend: this sport's share of an even daily pace through the rest of the month, never touching
    the last `reserve` credits (kept for the other bots)."""
    if left is None:
        return 10 ** 6  # the API did not say: the plan has no visible cap
    now = now or datetime.now(timezone.utc)
    return max(0, int((left - reserve) / _days_left(now) * share))


def fetch(sport: str, markets: list[str], snap_path, hours: float = 30, every_hours: float = 20, share: float = 0.35) -> dict | None:
    """Download the next games' player props for `sport` (an Odds API key such as basketball_nba). `markets` are in priority
    order; only as many as the paced budget allows are requested. Saves and returns a snapshot; returns the saved one when it is
    recent enough or nothing could be fetched."""
    old = None
    if snap_path.exists():
        old = json.load(gzip.open(snap_path, "rt"))
        age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(old["fetched_at"])).total_seconds() / 3600
        if age_h < every_hours and any(b.get("markets") for e in old.get("events", []) for b in e.get("bookmakers", [])):
            print(f"Odds ({sport}): using the snapshot from {age_h:.1f}h ago")
            return old
    key = os.environ["ODDS_API_KEY"]
    s = requests.Session()
    ev = s.get(f"{HOST}/{sport}/events", params={"apiKey": key}, timeout=60)  # free: costs no credits
    ev.raise_for_status()
    left = ev.headers.get("x-requests-remaining")
    left = int(float(left)) if left not in (None, "") else None
    now = datetime.now(timezone.utc)
    soon = [e for e in ev.json() if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= now + timedelta(hours=hours)]
    if not soon:
        print(f"Odds ({sport}): no games in the next {hours:.0f}h (credits left {left})")
        return old
    n_regions = len(REGIONS.split(","))
    allow = budget(left, share, now)
    k = min(len(markets), allow // (len(soon) * n_regions))
    if k < 1:
        # Not even one market for every game fits today's share: take the soonest games with the top market only.
        games = allow // n_regions
        if games < 1:
            print(f"Odds ({sport}): {left} credits left this month; today's share ({allow}) is too small, keeping the old snapshot")
            return old
        soon, k = sorted(soon, key=lambda e: e["commence_time"])[:games], 1
    use = markets[:k]
    out = []
    for e in soon:
        r = s.get(f"{HOST}/{sport}/events/{e['id']}/odds", timeout=60,
                  params={"apiKey": key, "regions": REGIONS, "markets": ",".join(use), "oddsFormat": "american"})
        if r.status_code != 200:
            print(f"Odds ({sport}): event {e['id']} -> HTTP {r.status_code}")
            continue
        left = r.headers.get("x-requests-remaining", left)
        out.append(r.json())
    if not out:
        return old
    snap = {"fetched_at": now.isoformat(), "credits_left": left, "markets": use, "events": out}
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(snap_path, "wt") as f:
        json.dump(snap, f)
    print(f"Odds ({sport}): {len(out)} games, markets {', '.join(use)}; "
          f"{sum(len(b['markets']) for e in out for b in e['bookmakers'])} book-markets, credits left {left}")
    return snap


def load(snap_path) -> dict | None:
    if not snap_path.exists():
        return None
    snap = json.load(gzip.open(snap_path, "rt"))
    age = datetime.now(timezone.utc) - datetime.fromisoformat(snap["fetched_at"])
    return snap if age < timedelta(hours=STALE_HOURS) else None


def long_lines(snap, proj: pd.DataFrame, market_stat: dict, name_col: str = "player", date_col: str = "date",
               stat_ok=None) -> pd.DataFrame:
    """One row per player / stat / book / line, matched to `proj` by name and game date (Eastern): tip, ix (the proj row),
    stat, Book, dfs, Line, over, under (American prices; a pick'em board usually sends none or -137 style flat prices)."""
    if not snap or proj is None or proj.empty:
        return pd.DataFrame()
    keys = proj[name_col].map(name_key)
    dates = proj[date_col].astype(str).str[:10]
    index = {}
    for ix, k, d in zip(proj.index, keys, dates):
        index.setdefault((k, d), ix)
    now = datetime.now(timezone.utc)
    rows = []
    for ev in snap["events"]:
        tip = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        if tip <= now:
            continue  # a reused snapshot can hold games that have started
        day = tip.astimezone(ET).strftime("%Y-%m-%d")
        for bk in ev.get("bookmakers", []):
            if bk["key"] in SKIP_BOOKS:
                continue
            for m in bk.get("markets", []):
                stat = market_stat.get(m["key"])
                if not stat:
                    continue
                by = {}
                for o in m["outcomes"]:
                    by.setdefault((o.get("description"), o.get("point")), {})[o["name"]] = o.get("price")
                for (player, pt), sides in by.items():
                    if pt is None or player is None:
                        continue
                    ix = index.get((name_key(player), day))
                    if ix is None or (stat_ok is not None and not stat_ok(ix, stat)):
                        continue
                    rows.append({"tip": ev["commence_time"], "ix": ix, "stat": stat, "Book": DFS.get(bk["key"], bk["title"]),
                                 "dfs": bk["key"] in DFS, "Line": float(pt), "over": sides.get("Over"), "under": sides.get("Under")})
    d = pd.DataFrame(rows)
    return d.drop_duplicates(["ix", "stat", "Book", "Line"]) if len(d) else d


def no_vig_over(over, under) -> float:
    """The book's own chance of the Over with its margin removed (NaN without both prices)."""
    if over is None or under is None or pd.isna(over) or pd.isna(under):
        return float("nan")
    po, pu = american_prob(over), american_prob(under)
    return po / (po + pu)
