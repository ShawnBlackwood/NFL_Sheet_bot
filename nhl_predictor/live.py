"""NHL live bot: learner (log pre-game projections and game predictions, grade them from box scores, accuracy report),
Picker (PrizePicks/Underdog/Polymarket slip accounts built on the shared core) and the Google Sheet writer.

    python live.py     # after run_all.py

Slip legs come from the Lines Inbox tab (paste real PrizePicks / Underdog NHL lines: there is no public NHL prop feed).
Memory lives in NHL_MEMORY_DIR (the workflow keeps it on the `nhl-model-memory` branch)."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import odds
import publish
import upsets
import fades
from config import CURRENT_SEASON, MEMORY, OUTPUT, PROCESSED, RAW, SPREADSHEET_ID, STATS
from core import calibrate, gsheets, styling, upset
import core.feedback as feedback
import core.slips as core_slips
from core.market import blend, clv_table, load_rule, read_weight, tune_rule, weight
from core.tz import et_naive_to_ct
from core.polymarket import norm_name
from core.slips import (INBOX_COLS, LEDGER_COLS, PLATFORMS, account_tab, balance, build_slips, ensure_columns, load_csv,
                        place_proposals, refresh_proposals, settle as settle_slips, slips_tab, write_picker_tabs)
from sim import Chances

ET = publish.ET
LOG_FILE, GAME_LOG = MEMORY / "prop_log.csv.gz", MEMORY / "game_log.csv.gz"
BOOK_LOG = MEMORY / "book_prop_log.csv.gz"  # every real book / pick'em prop line the bot priced before the game
BOOK_COLS = ["game_id", "date", "player_id", "player", "stat", "book", "line", "p_over", "book_over", "first_logged", "actual", "result"]
TOTALS_FILE = MEMORY / "total_lines.csv.gz"  # every pre-game Polymarket total line the bot priced, first seen before puck drop
TOTALS_COLS = ["game_id", "line", "p_bot0", "market0", "first_logged", "act_total"]
SLIPS_FILE, LEDGER_FILE = MEMORY / "picker_slips.csv.gz", MEMORY / "picker_ledger.csv.gz"
FEEDBACK_FILE = MEMORY / "picker_feedback.json"
INBOX_TAB, SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB, ACCURACY_TAB = ("Lines Inbox", "Picker Slips", "Picker Account", "Picker Legs",
                                                              "Prop Accuracy")
LOCAL_INBOX = OUTPUT.parent / "lines_inbox.csv"
LABEL_TO_STAT = {v: k for k, v in STATS.items()}


def name_key(name: str):
    """(first initial, last name): the league's box scores abbreviate names ("C. McDavid"), lines list full ones."""
    parts = norm_name(str(name)).split()
    return (parts[0][0], parts[-1]) if parts else ("", "")


def now_utc():
    return datetime.now(timezone.utc)


def actuals() -> pd.DataFrame:
    cols = ["game_id", "player_id", "played", *STATS]
    pg = pd.read_csv(PROCESSED / "player_games.csv", usecols=cols, low_memory=False, dtype={"game_id": str, "player_id": str})
    return pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712


def final_games() -> set:
    tg = pd.read_csv(PROCESSED / "team_games.csv", usecols=["game_id", "played"], dtype={"game_id": str})
    return set(tg[tg.played == True].game_id)  # noqa: E712


# ------------------------------------------------------------------ learner
LOG_COLS = ["game_id", "date", "player_id", "player", "stat", "line", "p_over", "projection", "first_logged", "last_logged",
            "actual", "result"]
GAME_COLS = ["game_id", "date", "away", "home", "p_home", "market_home", "first_logged", "last_logged", "result_home_win",
             "tip_utc", "p_home0", "market_home0", "exp_home", "exp_away", "act_home", "act_away"]  # exp_* = expected goals, act_* = final goals  # *0 = the bot's chance and the market's midpoint when first logged


def log_predictions(proj, dists, pred, edges, stamp):
    """Record the bot's pre-game chance for every projected player line and every game (kept until the game is final)."""
    final = final_games()
    log = load_csv(LOG_FILE, LOG_COLS)
    log["game_id"], log["player_id"] = log.game_id.astype(str), log.player_id.astype(str)
    ch = Chances(proj, dists)
    rows = []
    for ix, r in proj.iterrows():
        if str(r.game_id) in final:
            continue
        for stat in STATS:
            if r[stat] == r[stat]:
                line = float(np.floor(r[stat]) + 0.5)
                rows.append({"game_id": str(r.game_id), "date": r.date, "player_id": str(r.player_id), "player": r["name"],
                             "stat": stat, "line": line, "p_over": ch.over(ix, stat, line), "projection": float(r[stat]),
                             "last_logged": stamp})
    new = pd.DataFrame(rows)
    key = ["game_id", "player_id", "stat"]
    if len(new):
        old = log.set_index(key)
        for r in new.itertuples(index=False):
            k = (r.game_id, r.player_id, r.stat)
            if k in old.index and pd.isna(old.loc[k, "result"]):
                old.loc[k, ["line", "p_over", "projection", "last_logged"]] = [r.line, r.p_over, r.projection, r.last_logged]
        log = old.reset_index()
        have = set(zip(log.game_id, log.player_id, log.stat))
        add = new[[(r.game_id, r.player_id, r.stat) not in have for r in new.itertuples()]]
        log = pd.concat([log, add.assign(first_logged=stamp)], ignore_index=True)[LOG_COLS]
    # games: the market figure is the no-vig midpoint, updated only before puck drop (so the last one is the closing price)
    gl = load_csv(GAME_LOG, GAME_COLS)
    for c in GAME_COLS:
        if c not in gl:
            gl[c] = np.nan
    gl["game_id"], gl["tip_utc"] = gl.game_id.astype(str), gl.tip_utc.astype(object)
    gl["p_home0"], gl["market_home0"] = gl.p_home0.fillna(gl.p_home), gl.market_home0.fillna(gl.market_home)
    mk = {}
    if len(edges):
        for e in edges[edges.Market.str.startswith("Moneyline")].to_dict("records"):
            mk.setdefault(str(e["game_id"]), []).append((e["Market"].split(": ")[1], e["Market %"] / 100))  # no-vig midpoint
    up = {g["game_id"]: g for g in json.loads((RAW / "upcoming.json").read_text())}
    now = datetime.now(timezone.utc)
    for r in pred.itertuples():
        gid = str(r.game_id)
        if gid in final or gid not in up or datetime.fromisoformat(up[gid]["start_utc"].replace("Z", "+00:00")) <= now:
            continue
        hn = next(v["name"] for v in up[gid]["teams"].values() if v["home"])
        price = next((p for n, p in mk.get(gid, []) if n == hn), np.nan)
        if gid in set(gl.game_id):
            i = gl.index[gl.game_id == gid][0]
            if pd.isna(gl.loc[i, "result_home_win"]):
                gl.loc[i, ["p_home", "last_logged", "tip_utc", "exp_home", "exp_away"]] = [r.p_home, stamp, up[gid]["start_utc"],
                                                                                      r.lam_home, r.lam_away]
                if price == price:
                    gl.loc[i, "market_home"] = price
                    if pd.isna(gl.loc[i, "market_home0"]):
                        gl.loc[i, "market_home0"] = price
        else:
            gl.loc[len(gl)] = [gid, r.date, r.away, r.home, r.p_home, price, stamp, stamp, np.nan, up[gid]["start_utc"], r.p_home, price,
                               r.lam_home, r.lam_away, np.nan, np.nan]
    return log, gl


def log_book_lines(proj, dists, stamp):
    """Real prop lines (sportsbooks and the PrizePicks / Underdog boards from The Odds API) with the bot's raw chance of the Over
    and the book's no-vig chance, logged the first time each line is seen before the game, then graded from the box score.
    The Prop Accuracy tab's own rows grade the bot's lines (its projection rounded to .5), which says little about beating a
    book: Dec 4, 2026 audit. These rows are the test against real lines."""
    log = load_csv(BOOK_LOG, BOOK_COLS)
    for c in ("game_id", "player_id", "book"):
        log[c] = log[c].astype(str)
    if odds.configured():
        d = odds.long_lines(odds.load(), proj)
        if len(d):
            ch, final, rows = Chances(proj, dists), final_games(), []
            for r in d.itertuples():
                p = proj.loc[r.ix]
                if str(p.game_id) in final:
                    continue
                fair = np.nan
                if pd.notna(r.over) and pd.notna(r.under):
                    po, pu = odds.american_prob(float(r.over)), odds.american_prob(float(r.under))
                    fair = po / (po + pu)
                rows.append({"game_id": str(p.game_id), "date": p.date, "player_id": str(p.player_id), "player": p["name"], "stat": r.stat,
                             "book": str(r.Book), "line": float(r.Line), "p_over": ch.over(r.ix, r.stat, float(r.Line)), "book_over": fair,
                             "first_logged": stamp})
            new = pd.DataFrame(rows)
            if len(new):
                key = ["game_id", "player_id", "stat", "book", "line"]
                have = set(map(tuple, log[key].astype(str).values)) if len(log) else set()
                new = new[[tuple(map(str, k)) not in have for k in new[key].values]].drop_duplicates(key)
                log = pd.concat([log, new], ignore_index=True)[BOOK_COLS]
    log, _ = grade(log, pd.DataFrame(columns=GAME_COLS))
    log.to_csv(BOOK_LOG, index=False, compression="gzip")
    return log


def book_rows(bl) -> list:
    """Prop Accuracy rows for real book lines: how often the bot's side came in, and its error score next to the book's."""
    out = []
    g = bl[bl.result.isin(["OVER", "UNDER"])].copy() if len(bl) else bl
    if not len(g):
        return out
    g["won"] = (g.result == "OVER").astype(float)
    g["p_over"], g["book_over"] = g.p_over.astype(float), g.book_over.astype(float)
    g["right"] = (np.sign(g.p_over - 0.5) == np.sign(g.won - 0.5)).astype(float)
    for item, d in [("All book lines", g)] + [(STATS.get(s, s), x) for s, x in g.groupby("stat")] + [
            (f"Book: {b}", x) for b, x in g.groupby("book")]:
        pr = d[d.book_over.notna()]
        out.append({"Section": "Real book lines", "Item": item, "Graded": len(d), "Lean Right %": round(100 * d.right.mean(), 1),
                    "Bot Brier": round(float(((d.p_over - d.won) ** 2).mean()), 4),
                    "Book Brier": round(float(((pr.book_over - pr.won) ** 2).mean()), 4) if len(pr) else np.nan,
                    "Bot Brier (priced lines)": round(float(((pr.p_over - pr.won) ** 2).mean()), 4) if len(pr) else np.nan})
    return out


def log_totals(edges, gl, stamp):
    """Remember the first pre-game Polymarket total line of each game the bot priced (its Over chance and the no-vig market Over
    chance), then grade it from the final goals in the game log."""
    t = load_csv(TOTALS_FILE, TOTALS_COLS)
    t["game_id"] = t.game_id.astype(str)
    have = set(zip(t.game_id, t.line.astype(float)))
    tips = {str(r.game_id): r.tip_utc for r in gl.itertuples()}
    now = datetime.now(timezone.utc)
    new = []
    if len(edges):
        for e in edges[edges.Market.str.startswith("Total ")].to_dict("records"):
            gid, tip = str(e["game_id"]), tips.get(str(e["game_id"]))
            if not isinstance(tip, str) or datetime.fromisoformat(tip.replace("Z", "+00:00")) <= now:
                continue
            line = float(e["Market"].split(":")[0].split()[-1])
            p, m = e["Bot Chance %"] / 100, e["Market %"] / 100
            p_over, m_over = (p, m) if e["Market"].endswith("Over") else (1 - p, 1 - m)
            if (gid, line) not in have:
                have.add((gid, line))
                new.append({"game_id": gid, "line": line, "p_bot0": p_over, "market0": m_over, "first_logged": stamp})
    if new:
        t = pd.concat([t, pd.DataFrame(new)], ignore_index=True)[TOTALS_COLS]
    fin = {str(r.game_id): r.act_home + r.act_away for r in gl[gl.act_home.notna() & gl.act_away.notna()].itertuples()}
    t["act_total"] = [fin.get(g, a) for g, a in zip(t.game_id, t.act_total)]
    t.to_csv(TOTALS_FILE, index=False, compression="gzip")
    return t


def totals_tab(t) -> pd.DataFrame:
    """Totals vs Market: the bot's Over chance (Poisson from its expected goals) against Polymarket's no-vig price on every
    pre-game total line it priced, graded on the final score (each game counted once in the verdicts)."""
    from core import totals
    df = pd.DataFrame({"line": t.line, "p_bot": t.p_bot0, "p_mkt": t.market0, "actual": t.act_total, "game": t.game_id, "book": False})
    return totals.report(df, unit="goals", note="Logging of Polymarket total lines started on 12/4/2026; the tab fills in as games "
                         "finish. Overtime goals count (Polymarket totals include overtime; shootouts add one goal to the winner).")


def grade(log, gl):
    act, final = actuals(), final_games()
    today = datetime.now(ET).strftime("%Y-%m-%d")
    log["result"] = log.result.astype(object)  # an all-empty column reloads as numbers; it will hold OVER / UNDER / VOID
    for i, r in log[log.result.isna()].iterrows():
        k = (str(r.game_id), str(r.player_id))
        if k in act.index:
            a = float(act.loc[k, r.stat])
            log.loc[i, ["actual", "result"]] = [a, "VOID" if a == r.line else ("OVER" if a > r.line else "UNDER")]
        elif str(r.game_id) in final and r.date < today:
            log.loc[i, ["actual", "result"]] = [np.nan, "VOID"]  # did not play
    if gl is None or not len(gl):
        return log, gl
    tg = pd.read_csv(PROCESSED / "team_games.csv", dtype={"game_id": str})
    home = tg[(tg.home == 1) & (tg.played == True)].set_index("game_id")  # noqa: E712
    for i, r in gl[gl.result_home_win.isna() | gl.act_home.isna()].iterrows():
        if r.game_id in home.index:
            gf, ga = float(home.loc[r.game_id, "gf"]), float(home.loc[r.game_id, "ga"])
            gl.loc[i, ["result_home_win", "act_home", "act_away"]] = [float(gf > ga), gf, ga]
    return log, gl


def accuracy_tab(log, gl, bl=None) -> pd.DataFrame:
    rows = []
    g = gl[gl.result_home_win.notna()]
    if len(g):
        y, p = g.result_home_win.astype(float), g.p_home.astype(float)
        m = g[g.market_home.notna()]
        rows.append({"Section": "Games", "Item": "Home win chance", "Graded": len(g),
                     "Lean Right %": round(100 * np.mean((p > 0.5) == (y == 1)), 1), "Bot Brier": round(float(np.mean((p - y) ** 2)), 4),
                     "Polymarket Brier": round(float(np.mean((m.market_home.astype(float) - m.result_home_win.astype(float)) ** 2)), 4)
                     if len(m) else np.nan})
    pg = log[log.result.isin(["OVER", "UNDER"])].copy()
    if len(pg):
        pg["won"] = (pg.result == "OVER").astype(float)
        pg["right"] = (np.sign(pg.p_over - 0.5) == np.sign(pg.won - 0.5)).astype(float)
        for stat, d in [("All stats", pg)] + [(STATS[s], x) for s, x in pg.groupby("stat")]:
            rows.append({"Section": "Players", "Item": stat, "Graded": len(d), "Lean Right %": round(100 * d.right.mean(), 1),
                         "Bot Brier": round(float(((d.p_over - d.won) ** 2).mean()), 4), "Polymarket Brier": np.nan})
    rows += book_rows(bl if bl is not None else pd.DataFrame(columns=BOOK_COLS))
    if not rows:
        return pd.DataFrame({"Note": ["Nothing graded yet. Every projection is logged at its nearest .5 line, and every game with the bot's "
                                      "win chance and Polymarket's price, before the game, then graded from the box score afterwards; "
                                      "this tab fills in as games finish."]})
    return pd.DataFrame(rows)


def division_tab(log, gl) -> pd.DataFrame:
    """Game winners and prop leans right %, by conference and division (a game counts for both teams' groups)."""
    from core import divisions
    groups = divisions.pro_groups(divisions.NHL)
    g = gl[gl.result_home_win.notna()].copy()
    g["right"] = ((g.p_home0.fillna(g.p_home).astype(float) > 0.5) == (g.result_home_win.astype(float) == 1)).astype(float)
    g["conf"] = np.maximum(g.p_home0.fillna(g.p_home).astype(float), 1 - g.p_home0.fillna(g.p_home).astype(float))
    parts = [divisions.table(g, ["home", "away"], {"Game winners right": ("right", "conf")}, groups)] if len(g) else []
    pg = log[log.result.isin(["OVER", "UNDER"])].copy()
    if len(pg) and (PROCESSED / "player_games.csv").exists():
        t = pd.read_csv(PROCESSED / "player_games.csv", usecols=["game_id", "player_id", "team"], dtype=str, low_memory=False)
        team = dict(zip(zip(t.game_id, t.player_id), t.team))
        pg["team"] = [team.get((str(a), str(b))) for a, b in zip(pg.game_id, pg.player_id)]
        pg["right"] = (np.sign(pg.p_over - 0.5) == np.sign((pg.result == "OVER").astype(float) - 0.5)).astype(float)
        pg["conf"] = np.maximum(pg.p_over, 1 - pg.p_over)
        parts.append(divisions.table(pg, ["team"], {"Prop leans right": ("right", "conf")}, groups))
    parts = [p for p in parts if "Note" not in p.columns]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Note": ["Nothing graded yet."]})


def type_tab(log, gl) -> pd.DataFrame:
    """Accuracy by prediction type: game outcomes, every logged player line by stat, and the picker's slip legs by stat.
    Totals and the puck line are graded from the expected goals logged before each game (from Dec 3, 2026)."""
    from core import bytype
    rows = []
    g = gl[gl.result_home_win.notna() & gl.p_home.notna()]
    if len(g):
        p = g.p_home.astype(float)
        rows.append(bytype.row("Live", "Outcome", "Game winner (moneyline)", bytype.lean_right(p, g.result_home_win.astype(float)),
                               np.maximum(p, 1 - p), means="The team the bot gave over 50% won (overtime and shootouts count)"))
    t = gl[gl.act_home.notna() & gl.exp_home.notna()] if "exp_home" in gl else gl.iloc[:0]
    t = t[["exp_home", "exp_away", "act_home", "act_away"]].astype(float) if len(t) else t
    if len(t):
        from scipy.stats import poisson
        lam, act = t.exp_home + t.exp_away, t.act_home + t.act_away
        p_over = 1 - poisson.cdf(5, lam)
        rows.append(bytype.row("Live", "Total goals", "Over/under 5.5", bytype.lean_right(p_over, (act > 5.5).astype(float)),
                               np.maximum(p_over, 1 - p_over), (act - lam).abs(), "goals",
                               "The side of 5.5 the bot's expected goals leaned matched the final (5.5 is the most common NHL line)"))
        tt_lam = pd.concat([t.exp_home, t.exp_away], ignore_index=True)
        tt_act = pd.concat([t.act_home, t.act_away], ignore_index=True)
        p_tt = 1 - poisson.cdf(2, tt_lam)
        rows.append(bytype.row("Live", "Team total", "Over/under 2.5 goals", bytype.lean_right(p_tt, (tt_act > 2.5).astype(float)),
                               np.maximum(p_tt, 1 - p_tt), (tt_act - tt_lam).abs(), "goals",
                               "The side of 2.5 the bot leaned for each team's goals matched the final"))
        diff_lam, diff_act = t.exp_home - t.exp_away, t.act_home - t.act_away
        fav_home = diff_lam >= 0
        win_by2 = lambda a, b: float(sum(poisson.pmf(k, a) * poisson.cdf(k - 2, b) for k in range(2, 16)))  # noqa: E731
        p_cover = np.array([win_by2(lh, la) if fh else win_by2(la, lh) for lh, la, fh in zip(t.exp_home, t.exp_away, fav_home)])
        covered = np.where(fav_home, diff_act >= 2, diff_act <= -2).astype(float)
        rows.append(bytype.row("Live", "Spread (puck line)", "Favourite -1.5", bytype.lean_right(p_cover, covered),
                               np.maximum(p_cover, 1 - p_cover), (diff_act - diff_lam).abs(), "goals of margin",
                               "The bot's lean on whether its favourite wins by 2+ matched the final (empty-net goals count)"))
    pg = log[log.result.isin(["OVER", "UNDER"])].copy()
    if len(pg):
        pg["stat_name"] = pg.stat.map(STATS).fillna(pg.stat)
        pg["right"] = bytype.lean_right(pg.p_over, (pg.result == "OVER").astype(float))
        pg["conf"] = np.maximum(pg.p_over, 1 - pg.p_over)
        pg["miss"] = (pg.actual.astype(float) - pg.projection.astype(float)).abs()
        order = [STATS[k] for k in STATS if STATS[k] in set(pg.stat_name)]
        rows += bytype.by_detail("Live", "Player props", pg, "stat_name", "right", "conf", "miss", {v: v.lower() for v in STATS.values()},
                                 "The over/under side the bot leaned at its .5 line matched the box score", order)
    legs = bytype.slip_legs(SLIPS_FILE, STATS)
    if len(legs):
        rows += bytype.by_detail("Live", "Picker slip legs", legs, "stat", "right", "conf", None, "",
                                 "A leg the picker put in a placed slip hit")
    return bytype.frame(rows)


def clv_tab(gl) -> pd.DataFrame:
    """Closing line value of the side the bot favoured when it first priced each game (midpoints, pre-game only)."""
    d = gl[gl.p_home0.notna() & gl.market_home0.notna() & gl.market_home.notna()].copy()
    if d.empty:
        return pd.DataFrame({"Note": ["No games logged with both an entry and a closing Polymarket price yet."]})
    take_home = (d.p_home0.astype(float) - d.market_home0.astype(float)) >= 0
    p0 = np.where(take_home, d.p_home0, 1 - d.p_home0)
    entry = np.where(take_home, d.market_home0, 1 - d.market_home0)
    close = np.where(take_home, d.market_home, 1 - d.market_home)
    won = np.where(d.result_home_win.notna(), np.where(take_home, d.result_home_win == 1, d.result_home_win == 0), np.nan)
    # weekly; the game log keeps midpoints, so those stand in for prices (half the buy/sell gap cheaper than a real buy)
    d_ord = np.argsort(d.first_logged.astype(str).values, kind="stable") if "first_logged" in d else np.arange(len(d))
    adj = blend(p0, entry, read_weight(MEMORY / "market_weight.json"))
    tune_rule(MEMORY / "bet_rule.json", p0[d_ord], entry[d_ord], won[d_ord], p_adj=adj[d_ord])
    t = clv_table(p0, entry, close, won, entry, p_adj=adj)
    return t if len(t) else pd.DataFrame({"Note": ["Not enough priced games yet."]})


# ------------------------------------------------------------------- picker
def score_legs(proj, dists, inbox, tips, fb=None) -> pd.DataFrame:
    ch = Chances(proj, dists)
    board = None
    proj = proj.assign(key=proj["name"].map(name_key))
    rows = []
    if inbox.empty and odds.configured():  # no pasted lines: use the PrizePicks / Underdog boards from The Odds API
        board = odds.dfs_legs(odds.load(), proj)
        inbox = pd.DataFrame({"Player": board.Player, "Stat": board.stat.map(STATS), "Line": board.Line,
                              "Notes": board.Book}) if board is not None and len(board) else inbox
    for x in inbox.itertuples():
        stat = LABEL_TO_STAT.get(str(x.Stat).strip())
        try:
            line = float(str(x.Line).strip())
        except ValueError:
            continue
        hit = proj[proj.key == name_key(x.Player)].sort_values("date")
        if not stat or hit.empty or hit.iloc[0][stat] != hit.iloc[0][stat]:
            continue
        p = hit.iloc[0]
        p_over = float(blend(ch.over(p.name, stat, line), 0.5, read_weight(MEMORY / "market_weight.json")))  # anchored to an even line
        pick = "OVER" if p_over >= 0.5 else "UNDER"
        p_fb, muted = feedback.adjust_leg(max(p_over, 1 - p_over), stat, pick, fb or {})  # what graded results say about this stat and side
        if muted:
            continue  # this group has kept running well under the bot's chance: out of new slips until it recovers
        p_over = p_fb if pick == "OVER" else 1 - p_fb
        rows.append({"game_id": str(p.game_id), "kickoff": tips.get(str(p.game_id), p.date + " 19:00"),
                     "player_id": str(p.player_id), "player": p["name"], "team": p.team, "opp": p.opp, "stat": stat,
                     "line": line, "pick": pick, "p": max(p_over, 1 - p_over), "projection": float(p[stat]),
                     "source": (str(x.Notes) if str(x.Notes) in ("PrizePicks", "Underdog") else "Your board"), "pm_line": np.nan, "pm_price": np.nan, "pm_liquidity": np.nan, "pm_market": "", "note": ""})
    return pd.DataFrame(rows)


def leg_results(legs, final, act):
    out = []
    for l in legs:
        if str(l["game_id"]) not in final:
            return None
        k = (str(l["game_id"]), str(l["player_id"]))
        if k not in act.index:
            out.append("VOID")
            continue
        a = float(np.nan_to_num(act.loc[k, l["stat"]]))
        out.append("VOID" if a == l["line"] else ("HIT" if (a > l["line"]) == (l["pick"] == "OVER") else "MISS"))
    return out


def legs_tab(legs) -> pd.DataFrame:
    if legs is None or legs.empty:
        return pd.DataFrame({"Note": ["No legs yet. Paste PrizePicks / Underdog NHL lines into the Lines Inbox tab and the next run scores them."]})
    l = legs.sort_values(["kickoff", "p"], ascending=[True, False])  # in the order the games start
    return pd.DataFrame({"Player": l.player, "Team": l.team, "Opp": l.opp, "Stat": l.stat.map(STATS), "Line": l.line, "Pick": l.pick,
                         "Chance %": (100 * l.p).round(1), "Projection": l.projection.round(2), "Line Source": l.source,
                         "Puck drop (CT)": et_naive_to_ct(l.kickoff).values})


def build_feedback(log, slips) -> dict:
    """What the graded record tells the Picker (see core.feedback): per (stat, side) how often the bot's chance came true, and per
    risk tier how settled slips did against their predicted chance of a profit."""
    g = log[log.result.isin(["OVER", "UNDER"]) & log.p_over.notna()].copy()
    side = np.where(g.p_over.astype(float) >= 0.5, "OVER", "UNDER")
    g = g.assign(side=side, p=np.maximum(g.p_over.astype(float), 1 - g.p_over.astype(float)), y=(g.result == side).astype(float))
    fb = {"legs": feedback.leg_feedback(g, "stat", "side", "p", "y"), "tiers": feedback.tier_feedback(slips)}
    feedback.save(FEEDBACK_FILE, fb["legs"], fb["tiers"])
    core_slips.TIER_SCALE.clear()
    core_slips.TIER_SCALE.update(feedback.tier_scales(fb))
    return fb


def run_picker(proj, dists, inbox, stamp, log):
    slips = ensure_columns(load_csv(SLIPS_FILE))
    ledger = load_csv(LEDGER_FILE, LEDGER_COLS)
    final, act = final_games(), actuals()
    slips, ledger = settle_slips(slips, ledger, stamp, lambda legs: leg_results(legs, final, act))
    tips = publish.upcoming_tips()
    now_et = datetime.now(ET).replace(tzinfo=None)
    fb = build_feedback(log, slips)
    legs = score_legs(proj, dists, inbox, tips, fb)
    if len(legs):
        legs = legs[pd.to_datetime(legs.kickoff) > now_et]
    slips = refresh_proposals(slips, build_slips(legs), stamp, CURRENT_SEASON, 0)
    slips, ledger = place_proposals(slips, ledger, now_et, stamp)
    slips.to_csv(SLIPS_FILE, index=False, compression="gzip")
    ledger.to_csv(LEDGER_FILE, index=False, compression="gzip")
    print(f"Picker: {len(legs)} legs, {int((slips.status == 'proposed').sum())} proposed, {int((slips.status == 'placed').sum())} placed, "
          f"{int((slips.status == 'settled').sum())} settled; " + ", ".join(f"{p} ${balance(ledger, p):.2f}" for p in PLATFORMS))
    return slips, ledger, legs


# ------------------------------------------------------------------ sheets
styling.configure(
    tab_colors={**{t: styling.rgb(0.16, 0.45, 0.82) for t in ("Best Bets", "Games vs Polymarket", "Book Lines", "Picker Slips")},
                **{t: styling.rgb(0.93, 0.55, 0.13) for t in ("Game Predictions", "Player Projections", "Prop Ladders")},
                **{t: styling.rgb(0.45, 0.47, 0.52) for t in ("Overview", "Backtest", "Prop Accuracy", "Accuracy by Division", "Accuracy by Type", "Totals vs Market", "Model Comparison", "CLV Report", "Picker Feedback", "Learning")}},
    frozen_cols={"Player Projections": 1, "Prop Ladders": 1, "Book Lines": 1, "Games vs Polymarket": 1, "Game Predictions": 3, "Picker Slips": 2, "Picker Account": 2,
                 "Picker Legs": 1})


def publish_sheet(tabs):
    sh = gsheets.open_sheet(SPREADSHEET_ID)
    write_picker_tabs(sh, tabs, INBOX_TAB, INBOX_COLS, SLIPS_TAB, list(STATS.values()))
    order = ["Overview", "Best Bets", "Sink or Swim Upsets", "Sink or Swim Players", "Games vs Polymarket", "Book Lines", "Game Predictions", "Player Projections", "Prop Ladders", SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB,
             ACCURACY_TAB, "Accuracy by Type", "Totals vs Market", "Accuracy by Division", "CLV Report", "Picker Feedback", "Learning", "Backtest", "Model Comparison", INBOX_TAB]
    ids = {ws.title: ws.id for ws in sh.worksheets()}
    sh.batch_update({"requests": [{"updateSheetProperties": {"properties": {"sheetId": ids[n], "index": i}, "fields": "index"}}
                                  for i, n in enumerate(order) if n in ids]})
    print("Sheets: updated", ", ".join(tabs))


def learn(gl):
    """The confidence scale of the bot's goal-total chances, fitted on every graded game's over/under at the Polymarket-style lines
    (expected goals vs the final); markets.edges uses it on the totals from the next run."""
    from games import total_over
    p, y = [], []
    t = gl[gl.act_home.notna() & gl.exp_home.notna()] if "exp_home" in gl and "act_home" in gl else []
    for r in (t[["exp_home", "exp_away", "act_home", "act_away"]].astype(float).itertuples() if len(t) else []):
        for line in (5.5, 6.5):
            p.append(float(total_over(r.exp_home, r.exp_away, line)))
            y.append(float(r.act_home + r.act_away > line))
    return calibrate.learn(MEMORY / "calibration.json", {"total goals": (p, y)})


def main():
    stamp = now_utc().strftime("%Y-%m-%d %H:%M")
    load_rule(MEMORY / "bet_rule.json")  # the bet rule this bot tuned for itself, if it has earned one
    analysis, proj, dists, pred, edges = publish.build_tabs()
    log, gl = log_predictions(proj, dists, pred, edges, stamp)
    log, gl = grade(log, gl)
    log.to_csv(LOG_FILE, index=False, compression="gzip")
    gl.to_csv(GAME_LOG, index=False, compression="gzip")
    tl = log_totals(edges, gl, stamp)
    try:
        bl = log_book_lines(proj, dists, stamp)
    except Exception as ex:  # noqa: BLE001 - the book log is extra; never stop the run over it
        print(f"Book lines log skipped: {ex}")
        bl = None
    g = gl[gl.result_home_win.notna() & gl.p_home0.notna() & gl.market_home0.notna()]
    w = weight(MEMORY / "market_weight.json", g.p_home0.astype(float), g.market_home0.astype(float), g.result_home_win.astype(float))
    print(f"Learner: market weight {w:.2f} (graded games with a Polymarket price: {len(g)})")
    cal = learn(gl)
    configured = gsheets.sheets_configured(SPREADSHEET_ID)
    if configured:
        inbox = gsheets.read_tab(gsheets.open_sheet(SPREADSHEET_ID), INBOX_TAB)
        inbox = inbox if len(inbox) else pd.DataFrame(columns=INBOX_COLS)
    else:
        inbox = load_csv(LOCAL_INBOX, INBOX_COLS)
    slips, ledger, legs = run_picker(proj, dists, inbox, stamp, log)
    tabs = {**analysis, SLIPS_TAB: slips_tab(slips), ACCOUNT_TAB: account_tab(slips, ledger), LEGS_TAB: legs_tab(legs),
            ACCURACY_TAB: accuracy_tab(log, gl, bl), "Accuracy by Type": type_tab(log, gl), "Totals vs Market": totals_tab(tl), "Accuracy by Division": division_tab(log, gl), "CLV Report": clv_tab(gl), "Picker Feedback": feedback.tab(feedback.load(FEEDBACK_FILE)),
            "Learning": calibrate.tab(cal, [calibrate.weight_row("Polymarket moneylines", MEMORY / "market_weight.json")]),
            "Sink or Swim Upsets": upset.safe(upsets.build, stamp), "Sink or Swim Players": upset.safe(fades.build, stamp, label="Sink or Swim Players")}
    for name, df in tabs.items():
        df.to_csv(OUTPUT / f"{name.lower().replace(' ', '_')}.csv", index=False)
    if configured:
        publish_sheet(tabs)
    else:
        print("Sheets: not configured (set NHL_SPREADSHEET_ID and credentials); wrote CSVs to data/output")


if __name__ == "__main__":
    main()
