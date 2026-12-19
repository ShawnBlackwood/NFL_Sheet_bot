"""NFL pick'em app lines (PrizePicks, Underdog, Pick6 ...) and sportsbook lines from The Odds API (core.oddsapi).

Run by the Picker workflow (bot_picker.py), which runs through game days:
  * fetch(): once a day, paced to the shared monthly credits; the snapshot lives in the memory folder so the next run reuses it;
  * the App Lines tab: every app line with the bot's Over/Under estimate and the context behind it (projection, last-8 hit rate
    at that exact line, the player's games against this opponent, how this defence treats the position);
  * the Picker: when the Lines Inbox is empty, slips are built from the real app boards before the bot's own suggested lines;
  * grading: every app line is logged before kickoff and graded from the box score (book_prop_log.csv.gz).
Needs ODDS_API_KEY; without it nothing here runs and the tab says so.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import MEMORY, PROCESSED, STAT_COLUMNS  # first: it puts the repository root (the shared `core` package) on the path
from core import oddsapi

SPORT = "americanfootball_nfl"
# Priority order: the paced budget takes markets from the front.
MARKETS = {"player_reception_yds": "Receiving Yards", "player_receptions": "Receptions", "player_rush_yds": "Rush Yards",
           "player_pass_yds": "Pass Yards", "player_rush_reception_yds": "Rush+Rec Yds", "player_pass_tds": "Pass TDs",
           "player_pass_completions": "Pass Completions", "player_pass_attempts": "Pass Attempts",
           "player_rush_attempts": "Rush Attempts", "player_pass_interceptions": "Interceptions"}
SNAP = MEMORY / "odds_props.json.gz"
BOOK_LOG = MEMORY / "book_prop_log.csv.gz"
APP_LINES = MEMORY / "app_lines.csv.gz"  # this run's App Lines tab with game ids, for the Daily Lineup
BOOK_COLS = ["game_id", "date", "player_id", "player", "stat", "book", "line", "p_over", "book_over", "projection",
             "first_logged", "actual", "result"]
FLEX_BREAK_EVEN = 0.542
ET = ZoneInfo("America/New_York")
DVP = {"Pass Yards": "dvp_passing_yards", "Rush Yards": "dvp_rushing_yards", "Receiving Yards": "dvp_receiving_yards",
       "Receptions": "dvp_receptions"}


def configured() -> bool:
    return oddsapi.configured()


def fetch():
    # Sunday's slate is fetched from Saturday morning; one snapshot a day.
    return oddsapi.fetch(SPORT, list(MARKETS), SNAP, hours=36, every_hours=20, share=0.3)


def _with_dates(dists: pd.DataFrame) -> pd.DataFrame:
    games = pd.read_csv(PROCESSED / "games.csv", usecols=["game_id", "kickoff"]).set_index("game_id").kickoff
    d = dists.copy()
    d["date"] = d.game_id.map(games).astype(str).str[:10]  # kickoffs are Eastern
    return d


def lines(dists) -> pd.DataFrame:
    d = _with_dates(dists)
    # One distribution row per player and stat: match on name and date, then look the stat up for that player.
    first = d.drop_duplicates(["player", "date"])
    long = oddsapi.long_lines(oddsapi.load(SNAP), first, {k: v for k, v in MARKETS.items()})
    if long.empty:
        return long
    look = {(r.player, r.date, r.stat): ix for ix, r in zip(d.index, d.itertuples())}
    long["ix"] = [look.get((first.at[i, "player"], first.at[i, "date"], s)) for i, s in zip(long.ix, long.stat)]
    return long[long.ix.notna()].assign(ix=lambda x: x.ix.astype(int))


def _history():
    cols = ["player_id", "season", "week", "opponent_team", *{c for c in STAT_COLUMNS.values()}]
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False, usecols=lambda c: c in cols)
    return pg.sort_values(["season", "week"])


def _dvp():
    """How each defence has treated each position lately: yards / catches allowed above the league average (latest game)."""
    f = PROCESSED / "dvp.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f).sort_values("kickoff").drop_duplicates(["defense", "position"], keep="last")
    out = {}
    for stat, col in DVP.items():
        if col not in d:
            continue
        avg = d.groupby("position")[col].transform("mean")
        for r, a in zip(d.itertuples(), avg):
            v = getattr(r, col)
            if pd.notna(v) and pd.notna(a):
                out[(r.defense, r.position, stat)] = v - a
    return out


def estimates(dists) -> pd.DataFrame:
    from bot_predictor import over_prob
    from bot_learner import state
    from core.market import DEFAULT_W, blend
    d = lines(dists)
    if d.empty:
        return d
    dec = state()["decisions"]
    w = dec.get("market_weight_by_type", {}).get("Player Prop", dec.get("market_weight", DEFAULT_W))
    hist, dvp = _history(), _dvp()
    out = []
    for r in d.itertuples():
        p = dists.loc[r.ix]
        raw = float(over_prob(p.dist, p.center, p.scale, r.Line))
        fair = oddsapi.no_vig_over(r.over, r.under)
        p_over = float(blend(raw, fair if fair == fair else 0.5, w))
        side, chance = ("Over", p_over) if p_over >= 0.5 else ("Under", 1 - p_over)
        col = STAT_COLUMNS[r.stat]
        h = hist[hist.player_id == p.player_id]
        last = h.tail(8)[col].dropna() if col in h else pd.Series(dtype=float)
        vs = h[h.opponent_team == p.opp].tail(4)[col].dropna() if col in h else pd.Series(dtype=float)
        dv = dvp.get((p.opp, p.position, r.stat))
        target = FLEX_BREAK_EVEN if r.dfs else (fair if side == "Over" else 1 - fair)
        edge = 100 * (chance - target) if target == target else np.nan
        verdict = ("Strong" if chance >= 0.58 else "Playable" if chance >= FLEX_BREAK_EVEN else "Pass") if r.dfs else \
            ("Edge" if edge == edge and edge >= 2.5 else "Pass")
        out.append({"_tip": r.tip, "_gid": str(p.game_id), "_stat": r.stat, "Player": p.player, "Team": p.team, "Opp": p.opp, "Pos": p.position, "Stat": r.stat,
                    "App": r.Book, "Line": r.Line, "Projection": round(float(p.projection), 1), "Bot Over %": round(100 * p_over, 1),
                    "Lean": side, "Chance %": round(100 * chance, 1), "Edge (pts)": round(edge, 1) if edge == edge else np.nan,
                    "Verdict": verdict, "Last 8 avg": round(last.mean(), 1) if len(last) else np.nan,
                    "Last 8 over line": f"{int((last > r.Line).sum())}/{len(last)}" if len(last) else "",
                    "Vs opp avg": round(vs.mean(), 1) if len(vs) else np.nan, "Vs opp games": len(vs),
                    "Defence vs position": "" if dv is None or abs(dv) < 0.5 else f"{p.opp} vs {p.position}s {dv:+.1f}",
                    "Injury factor": round(float(p.inj_factor), 2) if "inj_factor" in dists and pd.notna(p.inj_factor) and p.inj_factor != 1 else ""})
    df = pd.DataFrame(out)
    df["_c"] = df.App.isin(oddsapi.COMPARE_ONLY)  # comparison-only apps (ParlayPlay) after the apps the user plays
    return df.sort_values(["_tip", "_c", "Chance %"], ascending=[True, True, False]).drop(columns="_c").reset_index(drop=True)


def tab(dists) -> pd.DataFrame:
    if not configured() and oddsapi.load(SNAP) is None:
        return pd.DataFrame({"Note": ["App lines (PrizePicks, Underdog and others) need the Odds API key: add ODDS_API_KEY to the "
                                      "NFL Picker workflow's secrets. Until then, paste a board into the Lines Inbox tab."]})
    df = estimates(dists)
    if len(df):
        df.to_csv(APP_LINES, index=False, compression="gzip")  # the Daily Lineup reads this from the memory branch
        df = df.drop(columns=["_tip", "_gid", "_stat"])
    if df.empty:
        return pd.DataFrame({"Note": ["No app lines matched this week's games yet (boards post a day or two ahead; the paced credit "
                                      "budget may also have skipped today's download)."]})
    return df


# Stats the bot has not beaten the pick'em break-even on: kept on the App Lines tab, left out of slips. None start here;
# graded app lines decide (fewer NFL games than NBA, so a smaller sample counts).
WEAK_START: set = set()
MIN_GRADED = 30


def weak_stats(bl=None) -> set:
    """Stats to keep out of slips: below the 6-pick Flex break-even on at least MIN_GRADED graded app lines; a starting-list
    stat comes back once it clears the break-even on that many. Stats are the display names ("Receiving Yards")."""
    if bl is None:
        from core.slips import load_csv
        bl = load_csv(BOOK_LOG, BOOK_COLS)
    weak = set(WEAK_START)
    g = bl[bl.result.isin(["OVER", "UNDER"])] if len(bl) else bl
    for s, x in (g.groupby("stat") if len(g) else []):
        if len(x) < MIN_GRADED:
            continue
        right = (np.sign(x.p_over.astype(float) - 0.5) == np.sign((x.result == "OVER").astype(float) - 0.5)).mean()
        (weak.add if right < FLEX_BREAK_EVEN else weak.discard)(s)
    return weak


def board(dists) -> pd.DataFrame:
    """Pick'em app lines as candidate slip legs, PrizePicks first (one line per player and stat), without weak stats or
    comparison-only apps (ParlayPlay)."""
    d = lines(dists)
    if d.empty:
        return d
    d = d[d.dfs].copy()
    weak = weak_stats()
    if weak:
        print(f"App board: leaving {', '.join(sorted(weak))} out of slips (below break-even)")
        d = d[~d.stat.isin(weak)]
    d = d[~d.Book.isin(oddsapi.COMPARE_ONLY)]
    d["_o"] = d.Book.map({"PrizePicks": 0, "Underdog": 1}).fillna(2)
    return d.sort_values("_o").drop_duplicates(["ix", "stat"]).drop(columns="_o")


def log_lines(dists, stamp) -> pd.DataFrame:
    """Log each app / book line the first time it is seen before kickoff, then grade it from the box score."""
    from bot_predictor import over_prob
    from core.slips import load_csv
    log = load_csv(BOOK_LOG, BOOK_COLS)
    for c in ("game_id", "player_id", "book"):
        log[c] = log[c].astype(str)
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    final = games.stats_final if "stats_final" in games else games.played
    if configured():
        d = lines(dists)
        new = []
        for r in d.itertuples() if len(d) else []:
            p = dists.loc[r.ix]
            if bool(final.get(p.game_id, False)):
                continue
            new.append({"game_id": str(p.game_id), "date": str(games.kickoff.get(p.game_id, ""))[:10], "player_id": str(p.player_id),
                        "player": p.player, "stat": r.stat, "book": str(r.Book), "line": float(r.Line),
                        "p_over": float(over_prob(p.dist, p.center, p.scale, r.Line)),
                        "book_over": oddsapi.no_vig_over(r.over, r.under), "projection": float(p.projection), "first_logged": stamp})
        if new:
            new = pd.DataFrame(new)
            key = ["game_id", "player_id", "stat", "book", "line"]
            have = set(map(tuple, log[key].astype(str).values)) if len(log) else set()
            new = new[[tuple(map(str, k)) not in have for k in new[key].values]].drop_duplicates(key)
            log = pd.concat([log, new], ignore_index=True)[BOOK_COLS]
    log["result"] = log.result.astype(object)  # an all-empty column reloads as numbers; it will hold OVER / UNDER / VOID
    open_rows = log.index[log.result.isna() | (log.result == "")]
    if len(open_rows):
        pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                         usecols=["game_id", "player_id", "played"] + list(set(STAT_COLUMNS.values())))
        pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712
        for i in open_rows:
            g, pid = log.at[i, "game_id"], log.at[i, "player_id"]
            if not bool(final.get(g, False)):
                continue
            if (g, pid) not in pg.index:
                log.loc[i, "result"] = "VOID"
                continue
            a = float(np.nan_to_num(pg.loc[(g, pid), STAT_COLUMNS[log.at[i, "stat"]]]))
            line = float(log.at[i, "line"])
            log.loc[i, ["actual", "result"]] = [a, "OVER" if a > line else ("UNDER" if a < line else "PUSH")]
    log.to_csv(BOOK_LOG, index=False, compression="gzip")
    return log


def accuracy_tab(bl) -> pd.DataFrame:
    """How the bot's side does on the lines the apps really set, by stat and by app."""
    g = bl[bl.result.isin(["OVER", "UNDER"])].copy() if len(bl) else bl
    if not len(g):
        return pd.DataFrame({"Note": ["No app lines graded yet. Every PrizePicks / Underdog line is logged before kickoff and graded "
                                      "from the box score; this fills in after the first game day with the Odds API key set."]})
    g["won"] = (g.result == "OVER").astype(float)
    g["p_over"] = g.p_over.astype(float)
    g["right"] = (np.sign(g.p_over - 0.5) == np.sign(g.won - 0.5)).astype(float)
    g["conf"] = np.maximum(g.p_over, 1 - g.p_over)
    out = []
    for item, d in [("All app lines", g)] + [(s, x) for s, x in g.groupby("stat")] + [(f"App: {b}", x) for b, x in g.groupby("book")]:
        c = d[d.conf >= 0.58]
        out.append({"Group": item, "Lines graded": len(d), "Lean Right %": round(100 * d.right.mean(), 1),
                    "Confident Lines (58 and up)": len(c), "Confident Right %": round(100 * c.right.mean(), 1) if len(c) else np.nan,
                    "Bot Brier": round(float(((d.p_over - d.won) ** 2).mean()), 4)})
    return pd.DataFrame(out)
