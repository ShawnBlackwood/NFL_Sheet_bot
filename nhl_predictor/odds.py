"""Player prop lines across books, from The Odds API (https://the-odds-api.com): DraftKings, FanDuel, BetMGM, Caesars,
PrizePicks, Underdog and others. It needs an API key (env ODDS_API_KEY, a GitHub secret in the workflow); without one this
module does nothing and the sheet says so. Cost: one credit per market per region per game, so the games fetched are limited to
those starting in the next ODDS_HOURS hours."""
import gzip
import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from config import MEMORY, RAW, STATS
import core.feedback as feedback
from core.market import blend, read_weight
from core.polymarket import norm_name

BASE = "https://api.the-odds-api.com/v4/sports/icehockey_nhl"
MARKETS = {"player_shots_on_goal": "sog", "player_points": "pts", "player_goals": "goals", "player_assists": "ast",
           "player_total_saves": "saves", "player_blocked_shots": "blk"}
# The free plan has 500 credits a month and one slate costs about 50 credits per region, so by default only the pick'em
# region (PrizePicks, Underdog) is fetched, at most once a day, for games in the next ODDS_HOURS hours; the snapshot is
# reused in between (started games are dropped). ODDS_REGIONS=us,us_dfs adds the sportsbooks on a paid plan.
REGIONS = os.environ.get("ODDS_REGIONS", "us_dfs")
HOURS = float(os.environ.get("ODDS_HOURS", 14))
EVERY_HOURS = float(os.environ.get("ODDS_EVERY_HOURS", 20))
MIN_CREDITS = int(os.environ.get("ODDS_MIN_CREDITS", 25))
DFS = {"prizepicks": "PrizePicks", "underdog": "Underdog"}
SNAP = RAW / "odds_props.json.gz"
STALE_HOURS = 30


def configured() -> bool:
    return bool(os.environ.get("ODDS_API_KEY"))


def american(x) -> str:
    """An American price as '+120' / '-110' (the API can send floats); '' when missing."""
    try:
        return f"{int(round(float(x))):+d}"
    except (TypeError, ValueError):
        return ""


def fetch() -> dict | None:
    """Download the next games' NHL player props; saves a snapshot and returns it. Skipped (returns the saved snapshot)
    when the last download is under EVERY_HOURS old or the credits left are below MIN_CREDITS."""
    old = None
    if SNAP.exists():
        old = json.load(gzip.open(SNAP, "rt"))
        age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(old["fetched_at"])).total_seconds() / 3600
        left = int(float(old.get("credits_left") or 0))
        has_lines = any(b.get("markets") for e in old.get("events", []) for b in e.get("bookmakers", []))
        if age_h < EVERY_HOURS and has_lines:
            print(f"Odds: using the snapshot from {age_h:.1f}h ago (credits left {left})")
            return old
        if left and left < MIN_CREDITS:
            print(f"Odds: only {left} credits left this month; keeping the old snapshot")
            return old
    key = os.environ["ODDS_API_KEY"]
    s = requests.Session()
    events = s.get(f"{BASE}/events", params={"apiKey": key}, timeout=60)
    events.raise_for_status()
    soon = datetime.now(timezone.utc) + timedelta(hours=HOURS)
    out = []
    remaining = events.headers.get("x-requests-remaining")
    for e in events.json():
        start = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        if start > soon or start < datetime.now(timezone.utc):
            continue
        r = s.get(f"{BASE}/events/{e['id']}/odds", timeout=60,
                  params={"apiKey": key, "regions": REGIONS, "markets": ",".join(MARKETS), "oddsFormat": "american"})
        if r.status_code != 200:
            print(f"Odds: event {e['id']} -> HTTP {r.status_code}")
            continue
        remaining = r.headers.get("x-requests-remaining", remaining)
        out.append(r.json())
    if not out:
        # Nothing starts soon (the games list is free); keep the old snapshot so the next run tries again.
        print(f"Odds: no NHL games in the next {HOURS:.0f}h; nothing downloaded (credits left {remaining})")
        return old
    snap = {"fetched_at": datetime.now(timezone.utc).isoformat(), "credits_left": remaining, "events": out}
    with gzip.open(SNAP, "wt") as f:
        json.dump(snap, f)
    print(f"Odds: {len(out)} games, {sum(len(b['markets']) for e in out for b in e['bookmakers'])} book-markets, "
          f"credits left {remaining}")
    return snap


def load() -> dict | None:
    if not SNAP.exists():
        return None
    snap = json.load(gzip.open(SNAP, "rt"))
    age = datetime.now(timezone.utc) - datetime.fromisoformat(snap["fetched_at"])
    return snap if age < timedelta(hours=STALE_HOURS) else None


def american_prob(price) -> float:
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def name_key(name: str):
    parts = norm_name(str(name)).split()
    return (parts[0][0], parts[-1]) if parts else ("", "")


def long_lines(snap, proj) -> pd.DataFrame:
    """One row per player / stat / book / line: Over and Under prices matched to our projected players."""
    if not snap:
        return pd.DataFrame()
    proj = proj.assign(key=proj["name"].map(name_key))
    up = json.loads((RAW / "upcoming.json").read_text())
    rows = []
    now = datetime.now(timezone.utc)
    for ev in snap["events"]:
        if datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00")) <= now:
            continue  # a reused snapshot can hold games that have started
        # The game: both teams' short names ("Oilers") end the full names the book uses ("Edmonton Oilers").
        game = next((g for g in up if all(ev["home_team"].endswith(v["name"]) or ev["away_team"].endswith(v["name"])
                                          for v in g["teams"].values())), None)
        if game is None:
            continue
        cand = proj[proj.team.isin(game["teams"]) & (proj.game_id.astype(str) == str(game["game_id"]))]
        for bk in ev["bookmakers"]:
            for m in bk["markets"]:
                stat = MARKETS.get(m["key"])
                if not stat:
                    continue
                by = {}
                for o in m["outcomes"]:
                    by.setdefault((o["description"], o.get("point")), {})[o["name"]] = o["price"]
                for (player, pt), sides in by.items():
                    if pt is None:
                        continue
                    hit = cand[(cand.key == name_key(player)) & cand[stat].notna()]
                    if hit.empty:
                        continue
                    p = hit.iloc[0]
                    rows.append({"tip": ev["commence_time"], "ix": p.name, "Player": p["name"], "Team": p.team, "Opp": p.opp, "Date": p.date, "stat": stat,
                                 "Book": DFS.get(bk["key"], bk["title"]), "dfs": bk["key"] in DFS, "Line": float(pt),
                                 "over": sides.get("Over"), "under": sides.get("Under")})
    return pd.DataFrame(rows)


def book_lines_tab(snap, proj, chances) -> pd.DataFrame:
    if not configured() and not snap:
        return pd.DataFrame({"Note": ["Prop lines across books need an Odds API key (secret ODDS_API_KEY on GitHub). Until then, paste "
                                      "PrizePicks / Underdog lines into the Lines Inbox tab."]})
    d = long_lines(snap, proj)
    if d.empty:
        return pd.DataFrame({"Note": ["No book prop lines matched an upcoming game right now (lines usually post a day ahead)."]})
    out = []
    w = read_weight(MEMORY / "market_weight.json")  # learned: how far the bot's number is moved from the market's
    fb = feedback.load(MEMORY / "picker_feedback.json")  # learned: how often each stat and side has really come in vs the bot's chance
    for r in d.itertuples():
        p_over = feedback.learned_over(chances.over(r.ix, r.stat, r.Line), r.stat, fb)
        if r.dfs:
            p_over = float(blend(p_over, 0.5, w))  # a pick'em line is set near even odds: anchor there
            side, p = ("Over", p_over) if p_over >= 0.5 else ("Under", 1 - p_over)
            out.append({"_tip": r.tip, "Player": r.Player, "Team": r.Team, "Opp": r.Opp, "Date": r.Date, "Stat": STATS[r.stat], "Book": r.Book,
                        "Line": r.Line, "Over Price": "", "Under Price": "", "Bot Over %": round(100 * p_over, 1), "Best Side": side,
                        "Bot Chance %": round(100 * p, 1), "Edge (pts)": round(100 * (p - 0.542), 1),
                        "Note": "pick'em, anchored to an even line: edge vs the 54.2% per-leg break-even of a 6-pick Flex"})
        elif pd.notna(r.over) and pd.notna(r.under):
            po, pu = american_prob(r.over), american_prob(r.under)
            fair_o = po / (po + pu)
            raw_over = p_over
            p_over = float(blend(p_over, fair_o, w))  # anchored to the book's no-vig price
            side, p, fair = ("Over", p_over, fair_o) if p_over - fair_o >= (1 - p_over) - (1 - fair_o) else ("Under", 1 - p_over, 1 - fair_o)
            price = r.over if side == "Over" else r.under
            out.append({"_tip": r.tip, "Player": r.Player, "Team": r.Team, "Opp": r.Opp, "Date": r.Date, "Stat": STATS[r.stat], "Book": r.Book,
                        "Line": r.Line, "Over Price": american(r.over), "Under Price": american(r.under), "Bot Over %": round(100 * raw_over, 1),
                        "Best Side": side, "Bot Chance %": round(100 * p, 1), "Edge (pts)": round(100 * (p - fair), 1),
                        "Note": f"anchored to the book's no-vig price; edge vs that price ({american(price)} quoted)"})
    df = pd.DataFrame(out)
    if df.empty:
        return pd.DataFrame({"Note": ["Books are posting lines, but none with both prices matched yet."]})
    df["Note"] = [("Still over 8 points after anchoring: check the lineup; " if e > 8 else "") + n
                  for e, n in zip(df["Edge (pts)"], df.Note)]
    # In the order the games start (soonest first), best anchored edge first within each game time.
    return df.sort_values(["_tip", "Edge (pts)"], ascending=[True, False]).drop(columns="_tip").reset_index(drop=True)


def dfs_legs(snap, proj) -> pd.DataFrame:
    """PrizePicks / Underdog lines as candidate slip legs (used when the Lines Inbox is empty)."""
    d = long_lines(snap, proj)
    return d[d.dfs] if len(d) else d
