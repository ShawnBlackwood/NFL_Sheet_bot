"""NBA pick'em app lines (PrizePicks, Underdog, Pick6 ...) and sportsbook lines from The Odds API (core.oddsapi).

Three uses:
  * the App Lines tab: every app line with the bot's Over/Under estimate and the context behind it (projection, last-10 hit
    rate at that exact line, the player's games against this opponent, how this defence treats the player's role, minutes,
    injury report);
  * the Picker: when the Lines Inbox is empty, slips are built from the real app boards before falling back to Polymarket;
  * grading: every app line is logged before tip-off and graded from the box score (book_prop_log), so Prop Accuracy can show
    how the bot does against the lines the apps actually set.
Needs ODDS_API_KEY; without it nothing here runs and the tab says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import MEMORY, PROCESSED, STATS  # first: it puts the repository root (the shared `core` package) on the path
import core.feedback as feedback
from core import oddsapi
from core.market import blend, read_weight

SPORT = "basketball_nba"
# Priority order: the paced budget takes markets from the front (the four the bot models best, then the rest).
MARKETS = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "tpm",
           "player_points_rebounds_assists": "pra", "player_blocks": "blk", "player_steals": "stl",
           "player_points_rebounds": "pr", "player_points_assists": "pa", "player_rebounds_assists": "ra",
           "player_turnovers": "tov", "player_blocks_steals": "stocks"}
SNAP = MEMORY / "odds_props.json.gz"  # on the memory branch, so the Daily Lineup can read the app lines too
BOOK_LOG = MEMORY / "book_prop_log.csv.gz"
APP_LINES = MEMORY / "app_lines.csv.gz"  # this run's App Lines tab with game ids, for the Daily Lineup
BOOK_COLS = ["game_id", "date", "player_id", "player", "stat", "book", "line", "p_over", "book_over", "projection",
             "first_logged", "actual", "result"]
FLEX_BREAK_EVEN = 0.542  # a 6-pick Flex pays out at this hit rate per leg; 0.577 for a 2-pick Power
MU = {"pts": "mu_pts", "reb": "mu_reb", "ast": "mu_ast", "tpm": "mu_tpm"}


def configured() -> bool:
    return oddsapi.configured()


def fetch():
    return oddsapi.fetch(SPORT, list(MARKETS), SNAP, hours=30, every_hours=20, share=0.4)


def lines(proj) -> pd.DataFrame:
    return oddsapi.long_lines(oddsapi.load(SNAP), proj, MARKETS,
                              stat_ok=lambda ix, s: f"{s}_dist" in proj.columns and pd.notna(proj.at[ix, s]))


def _history():
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["date", "player_id", "opp", "played", *[s for s in STATS if s != "stocks"], "stocks"])
    pg = pg[pg.played == True].sort_values("date")  # noqa: E712
    return pg


def _context(hist, pid, opp, stat, line):
    """Last-10 average and how often it beat this line; the player's last (up to 5) games against this opponent."""
    h = hist[hist.player_id == pid]
    last = h.tail(10)[stat].dropna()
    vs = h[h.opp == opp].tail(5)[stat].dropna()
    return (round(last.mean(), 1) if len(last) else np.nan,
            f"{int((last > line).sum())}/{len(last)}" if len(last) else "",
            round(vs.mean(), 1) if len(vs) else np.nan, len(vs))


def estimates(proj, chances, injuries=None) -> pd.DataFrame:
    """The bot's Over/Under estimate for every app line, with its context; sorted by game time, strongest lean first."""
    d = lines(proj)
    if d.empty:
        return d
    w = read_weight(MEMORY / "market_weight.json")
    fb = feedback.load(MEMORY / "picker_feedback.json")
    hist = _history()
    inj = injuries.set_index("player_id").status.to_dict() if injuries is not None and len(injuries) else {}
    out = []
    for r in d.itertuples():
        p = proj.loc[r.ix]
        raw = float(chances.over(r.ix, r.stat, r.Line))
        p_over = feedback.learned_over(raw, r.stat, fb)  # what graded results say about this stat
        fair = oddsapi.no_vig_over(r.over, r.under)
        # Anchor: a pick'em line is set near even, a sportsbook line at its own no-vig price.
        p_over = float(blend(p_over, fair if fair == fair else 0.5, w))
        side, chance = ("Over", p_over) if p_over >= 0.5 else ("Under", 1 - p_over)
        avg10, hits10, vs_avg, vs_n = _context(hist, p.player_id, p.opp, r.stat, r.Line)
        mu = p.get(MU.get(r.stat, ""), np.nan) if r.stat in MU else np.nan
        target = FLEX_BREAK_EVEN if r.dfs else (fair if side == "Over" else 1 - fair)
        edge = 100 * (chance - target) if target == target else np.nan
        verdict = ("Strong" if chance >= 0.58 else "Playable" if chance >= FLEX_BREAK_EVEN else "Pass") if r.dfs else \
            ("Edge" if edge == edge and edge >= 2.5 else "Pass")
        out.append({"_tip": r.tip, "_gid": str(p.game_id), "_stat": r.stat, "Player": p.player, "Team": p.team, "Opp": p.opp, "Stat": STATS[r.stat], "App": r.Book,
                    "Line": r.Line, "Projection": round(float(p[r.stat]), 1), "Bot Over %": round(100 * p_over, 1),
                    "Lean": side, "Chance %": round(100 * chance, 1), "Edge (pts)": round(edge, 1) if edge == edge else np.nan,
                    "Verdict": verdict, "Last 10 avg": avg10, "Last 10 over line": hits10,
                    "Vs opp avg": vs_avg, "Vs opp games": vs_n,
                    "Defence vs role": "" if mu != mu or abs(mu) < 0.25 else f"{p.opp} vs {p.get('role', '')}s {mu:+.1f}",
                    "Min (recent)": round(float(p.form_min), 1) if pd.notna(p.get("form_min")) else np.nan,
                    "Injury": inj.get(p.player_id, "")})
    df = pd.DataFrame(out)
    df["_c"] = df.App.isin(oddsapi.COMPARE_ONLY)  # comparison-only apps (ParlayPlay) after the apps the user plays
    return df.sort_values(["_tip", "_c", "Chance %"], ascending=[True, True, False]).drop(columns="_c").reset_index(drop=True)


def tab(proj, chances, injuries) -> pd.DataFrame:
    if not configured() and oddsapi.load(SNAP) is None:
        return pd.DataFrame({"Note": ["App lines (PrizePicks, Underdog and others) need the Odds API key: add ODDS_API_KEY to this "
                                      "bot's workflow secrets. Until then, paste a board into the Lines Inbox tab."]})
    df = estimates(proj, chances, injuries)
    if len(df):
        df.to_csv(APP_LINES, index=False, compression="gzip")  # the Daily Lineup reads this from the memory branch
        df = df.drop(columns=["_tip", "_gid", "_stat"])
    if df.empty:
        return pd.DataFrame({"Note": ["No app lines matched an upcoming game yet (boards usually post the day before; the paced "
                                      "credit budget may also have skipped today's download)."]})
    return df


# Stats the bot has not beaten the pick'em break-even on: kept on the App Lines tab, left out of slips. Assists start here
# (main-like lines, Dec 2026 audit: the bot's lean came in 51.8% of 380 times); graded app lines then decide (see weak_stats).
WEAK_START = {"ast"}
MIN_GRADED = 40


def weak_stats(bl=None) -> set:
    """Stats to keep out of slips: below the 6-pick Flex break-even on at least MIN_GRADED graded app lines; a starting-list
    stat comes back once it clears the break-even on that many."""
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


def board(proj) -> pd.DataFrame:
    """Pick'em app lines as candidate slip legs, PrizePicks first (one line per player and stat), without weak stats or
    comparison-only apps (ParlayPlay)."""
    d = lines(proj)
    if d.empty:
        return d
    weak = weak_stats()
    if weak:
        print(f"App board: leaving {', '.join(sorted(STATS.get(s, s) for s in weak))} out of slips (below break-even)")
    d = d[d.dfs & ~d.stat.isin(weak)].copy()
    d = d[~d.Book.isin(oddsapi.COMPARE_ONLY)]
    d["_o"] = d.Book.map({"PrizePicks": 0, "Underdog": 1}).fillna(2)
    return d.sort_values("_o").drop_duplicates(["ix", "stat"]).drop(columns="_o")


def log_lines(proj, chances, stamp, act, final) -> pd.DataFrame:
    """Log each app / book line the first time it is seen before tip-off (bot's raw Over chance, the book's no-vig chance), then
    grade it from the box score. `act` is the box-score table indexed by (game_id, player_id); `final` the finished game ids."""
    from core.slips import load_csv
    log = load_csv(BOOK_LOG, BOOK_COLS)
    for c in ("game_id", "player_id", "book"):
        log[c] = log[c].astype(str)
    if configured():
        d = lines(proj)
        new = []
        for r in d.itertuples() if len(d) else []:
            p = proj.loc[r.ix]
            if str(p.game_id) in final:
                continue
            new.append({"game_id": str(p.game_id), "date": p.date, "player_id": str(p.player_id), "player": p.player, "stat": r.stat,
                        "book": str(r.Book), "line": float(r.Line), "p_over": float(chances.over(r.ix, r.stat, float(r.Line))),
                        "book_over": oddsapi.no_vig_over(r.over, r.under), "projection": float(p[r.stat]), "first_logged": stamp})
        if new:
            new = pd.DataFrame(new)
            key = ["game_id", "player_id", "stat", "book", "line"]
            have = set(map(tuple, log[key].astype(str).values)) if len(log) else set()
            new = new[[tuple(map(str, k)) not in have for k in new[key].values]].drop_duplicates(key)
            log = pd.concat([log, new], ignore_index=True)[BOOK_COLS]
    log["result"] = log.result.astype(object)  # an all-empty column reloads as numbers; it will hold OVER / UNDER / VOID
    # Grade: the box score once the game is final; a player who did not play is void.
    for i in log.index[log.result.isna() | (log.result == "")]:
        g, pid = str(log.at[i, "game_id"]), log.at[i, "player_id"]
        if g not in final:
            continue
        try:
            row = act.loc[(g, int(float(pid)))]
        except (KeyError, ValueError):
            log.loc[i, "result"] = "VOID"
            continue
        a = float(row[log.at[i, "stat"]])
        log.loc[i, ["actual", "result"]] = [a, "OVER" if a > log.at[i, "line"] else ("UNDER" if a < log.at[i, "line"] else "PUSH")]
    log.to_csv(BOOK_LOG, index=False, compression="gzip")
    return log


def accuracy_rows(bl) -> list:
    """Prop Accuracy rows for app / book lines: how often the bot's side came in, against each app's break-even."""
    g = bl[bl.result.isin(["OVER", "UNDER"])].copy() if len(bl) else bl
    if not len(g):
        return [{"Stat": "App lines (PrizePicks, Underdog ...)", "Lines graded": 0}]
    g["won"] = (g.result == "OVER").astype(float)
    g["p_over"] = g.p_over.astype(float)
    g["right"] = (np.sign(g.p_over - 0.5) == np.sign(g.won - 0.5)).astype(float)
    g["conf"] = np.maximum(g.p_over, 1 - g.p_over)
    out = []
    for item, d in [("App lines: all", g)] + [(f"App lines: {STATS.get(s, s)}", x) for s, x in g.groupby("stat")] + \
            [(f"App: {b}", x) for b, x in g.groupby("book")]:
        c = d[d.conf >= 0.58]
        out.append({"Stat": item, "Lines graded": len(d), "Lean Right %": round(100 * d.right.mean(), 1),
                    "Confident Lines (58 and up)": len(c), "Confident Right %": round(100 * c.right.mean(), 1) if len(c) else np.nan,
                    "Bot Brier": round(float(((d.p_over - d.won) ** 2).mean()), 4)})
    return out
