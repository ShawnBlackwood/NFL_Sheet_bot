"""NBA live bots: the learner (log pre-game prop predictions, grade them, report accuracy) and the Picker
(PrizePicks/Underdog/Polymarket slip accounts), both built on the shared `core` package.

    python live.py            # after the collector/compiler/back-test: log, grade, build/place/settle slips,
                              # and publish to the Google Sheet (CSV/xlsx fallback when no sheet is configured)

Legs come from the Lines Inbox tab (paste real PrizePicks lines) or, if it is empty, from the live Polymarket
prop lines. Memory lives in NBA_MEMORY_DIR (the workflow keeps it on the `nba-model-memory` branch).
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import odds
import props
import upsets
import fades
import publish
from config import CURRENT_SEASON, MEMORY, OUTPUT, PROCESSED, RAW, SPREADSHEET_ID, STATS
from core import gsheets, styling, upset
import core.feedback as feedback
import core.slips as core_slips
from core.market import MAX_BOOK_SPREAD, bet_ok, blend, clv_table, load_rule, read_weight, real_book, tune_rule, weight
from core.tz import et_naive_to_ct

from sim import Chances
from core.polymarket import norm_name
from core.slips import (INBOX_COLS, LEDGER_COLS, PLATFORMS, account_tab, balance, build_slips, ensure_columns,
                        load_csv, place_proposals, refresh_proposals, settle as settle_slips, slips_tab,
                        write_picker_tabs)

LOG_FILE = MEMORY / "prop_log.csv.gz"
SLIPS_FILE = MEMORY / "picker_slips.csv.gz"
LEDGER_FILE = MEMORY / "picker_ledger.csv.gz"
FEEDBACK_FILE = MEMORY / "picker_feedback.json"
INBOX_TAB, SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB, ACCURACY_TAB = ("Lines Inbox", "Picker Slips", "Picker Account",
                                                              "Picker Legs", "Prop Accuracy")
LOCAL_INBOX = OUTPUT.parent / "lines_inbox.csv"
LABEL_TO_STAT = {v: k for k, v in STATS.items()}
ET = props.ET


def now_utc():
    return datetime.now(timezone.utc)


def tipoffs() -> dict:
    """{game_id: tip-off as a naive Eastern 'YYYY-MM-DD HH:MM' string} for the upcoming games."""
    up = json.loads((RAW / "upcoming.json").read_text())
    return {g["game_id"]: datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00")).astimezone(ET)
            .strftime("%Y-%m-%d %H:%M") for g in up}


def actuals() -> pd.DataFrame:
    """Box-score results indexed by (game_id, player_id) for every finished game."""
    cols = ["game_id", "player_id", "played", "min", *STATS]
    pg = pd.read_csv(PROCESSED / "player_games.csv", usecols=cols, low_memory=False)
    pg["game_id"] = pg.game_id.astype(str)
    pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"])  # noqa: E712
    return pg.set_index(["game_id", "player_id"])


def final_games() -> set:
    pg = pd.read_csv(PROCESSED / "player_games.csv", usecols=["game_id", "played"], low_memory=False)
    return set(pg[pg.played == True].game_id.astype(str))  # noqa: E712


# ------------------------------------------------------------------ learner
LOG_COLS = ["game_id", "date", "player_id", "player", "stat", "line", "p_over", "projection", "source",
            "over_price", "under_price", "first_logged", "last_logged", "actual", "result",
            "tip_utc", "p_over0", "over_price0", "under_price0",  # *0 = what the bot and the market said when first logged
            "inj_listed", "inj_factor"]  # on the injury report (Day-To-Day / Questionable / Doubtful) when logged; impact applied


def log_predictions(proj, dists, stamp):
    """Record the bot's pre-game chance for every live Polymarket prop line (updated until the game is final)."""
    log = load_csv(LOG_FILE, LOG_COLS)
    for c in LOG_COLS:  # older logs predate the entry / tip columns: their last prices stand in for the entry
        if c not in log:
            log[c] = np.nan
    log["tip_utc"], log["source"] = log.tip_utc.astype(object), log.source.astype(object)  # text columns reload as numbers when empty
    log["p_over0"] = log.p_over0.fillna(log.p_over)
    log["over_price0"], log["under_price0"] = log.over_price0.fillna(log.over_price), log.under_price0.fillna(log.under_price)
    pm, _ = props.polymarket_props()
    if pm.empty:
        return log
    proj = proj.assign(key=proj.player.map(norm_name))
    chances = Chances(proj, dists)
    final = final_games()
    rows = []
    for r in pm.itertuples():
        hit = proj[(proj.key == r.key) & (proj.date == r.date)]
        if hit.empty or str(hit.iloc[0].game_id) in final:
            continue
        p = hit.iloc[0]
        disp, use_model = dists[r.stat]
        rows.append({"game_id": str(p.game_id), "date": r.date, "player_id": p.player_id, "player": p.player,
                     "stat": r.stat, "line": r.line, "inj_listed": bool(p.get("inj_listed", False)),
                     "inj_factor": float(p.get(f"inj_factor_{r.stat}", 1.0)),
                     "p_over": chances.over(hit.index[0], r.stat, r.line),
                     "projection": float(p[r.stat]), "source": dists["_methods"][r.stat] if use_model else "recent average",
                     "over_price": r.over_price, "under_price": r.under_price, "last_logged": stamp,
                     "tip_utc": r.start_utc})
    new = pd.DataFrame(rows)
    if new.empty:
        return log
    log["game_id"] = log.game_id.astype(str)
    key = ["game_id", "player_id", "stat", "line"]
    old = log.set_index(key)
    for c in ("inj_listed", "inj_factor"):  # columns added Dec 4: an all-empty column reloads as numbers and refuses True/False
        old[c] = old[c].astype(object) if c in old else np.nan
    for r in new.itertuples(index=False):  # pre-game only: the closing price is the last one seen before the tip
        k = (r.game_id, r.player_id, r.stat, r.line)
        if k in old.index and pd.isna(old.loc[k, "result"]):
            old.loc[k, ["p_over", "projection", "source", "over_price", "under_price", "last_logged", "tip_utc", "inj_listed", "inj_factor"]] = [
                r.p_over, r.projection, r.source, r.over_price, r.under_price, r.last_logged, r.tip_utc, r.inj_listed, r.inj_factor]
    log = old.reset_index()
    have = set(zip(log.game_id, log.player_id, log.stat, log.line))
    add = new[[(r.game_id, r.player_id, r.stat, r.line) not in have for r in new.itertuples()]]
    add = add.assign(first_logged=stamp, p_over0=add.p_over, over_price0=add.over_price, under_price0=add.under_price)
    log = pd.concat([log, add], ignore_index=True)[LOG_COLS]
    return log


def grade(log):
    """Fill actual and result (OVER / UNDER / VOID) for logged lines whose games are final."""
    act = actuals()
    log["result"] = log.result.astype(object)  # an all-empty column reloads as numbers; it will hold OVER / UNDER / VOID
    for i, r in log[log.result.isna()].iterrows():
        k = (str(r.game_id), r.player_id)
        if k not in act.index:
            if str(r.game_id) in final_games() and r.date < datetime.now(ET).strftime("%Y-%m-%d"):
                log.loc[i, ["actual", "result"]] = [np.nan, "VOID"]  # did not play
            continue
        a = float(act.loc[k, r.stat])
        log.loc[i, ["actual", "result"]] = [a, "VOID" if a == r.line else ("OVER" if a > r.line else "UNDER")]
    return log


def accuracy_tab(log) -> pd.DataFrame:
    g = log[log.result.isin(["OVER", "UNDER"])].copy()
    if g.empty:
        return pd.DataFrame({"Note": ["Nothing graded yet. Every live Polymarket prop line is logged before the game and "
                                      "graded from the box score afterwards; this tab fills in as games finish."]})
    g["won"] = (g.result == "OVER").astype(float)
    g["market_p"] = (g.over_price + 1 - g.under_price) / 2
    g["lean_right"] = (np.sign(g.p_over - 0.5) == np.sign(g.won - 0.5)).astype(float)
    g["conf"] = np.maximum(g.p_over, 1 - g.p_over)
    g["real"] = real_book(g.over_price.astype(float) + g.under_price.astype(float) - 1)
    rows = []
    for stat, d in [("All stats", g)] + [(STATS[s], x) for s, x in g.groupby("stat")]:
        c = d[d.conf >= 0.58]
        rows.append({"Stat": stat, "Lines graded": len(d), "Lean Right %": round(100 * d.lean_right.mean(), 1),
                     "Confident Lines (58 and up)": len(c), "Confident Right %": round(100 * c.lean_right.mean(), 1) if len(c) else np.nan,
                     "Bot Brier": round(((d.p_over - d.won) ** 2).mean(), 4),
                     "Polymarket Brier": round(((d.market_p - d.won) ** 2).mean(), 4),
                     # The fair test: only lines with a real two-sided book, where the market's midpoint means something.
                     "Real-book lines": int(d.real.sum()),
                     "Bot Brier (real books)": round(((d.p_over - d.won)[d.real] ** 2).mean(), 4) if d.real.any() else np.nan,
                     "Polymarket Brier (real books)": round(((d.market_p - d.won)[d.real] ** 2).mean(), 4) if d.real.any() else np.nan})
    return pd.DataFrame(rows)


def division_tab(log) -> pd.DataFrame:
    """Prop leans right %, by the player's conference and division."""
    from core import divisions
    g = log[log.result.isin(["OVER", "UNDER"])].copy()
    if g.empty:
        return pd.DataFrame({"Note": ["Nothing graded yet."]})
    pg = pd.read_csv(PROCESSED / "player_games.csv", usecols=["game_id", "player_id", "team"], low_memory=False)
    team = dict(zip(zip(pg.game_id.astype(str), pg.player_id.astype(str)), pg.team))
    g["team"] = [team.get((str(a), str(b))) for a, b in zip(g.game_id, g.player_id)]
    g["right"] = (np.sign(g.p_over - 0.5) == np.sign((g.result == "OVER").astype(float) - 0.5)).astype(float)
    g["conf"] = np.maximum(g.p_over, 1 - g.p_over)
    g["conf_right"] = g.right.where(g.conf >= 0.58)
    return divisions.table(g, ["team"], {"Prop leans right": ("right", "conf"), "Confident leans right (58 and up)": ("conf_right", None)},
                           divisions.pro_groups(divisions.NBA))


def type_tab(log) -> pd.DataFrame:
    """Accuracy by prediction type: every logged prop line by stat, the confident leans, and the picker's slip legs by stat.
    This bot makes no game (winner, spread, total) predictions."""
    from core import bytype
    g = log[log.result.isin(["OVER", "UNDER"])].copy()
    rows = []
    if len(g):
        g["stat_name"] = g.stat.map(STATS).fillna(g.stat)
        g["right"] = bytype.lean_right(g.p_over, (g.result == "OVER").astype(float))
        g["conf"] = np.maximum(g.p_over, 1 - g.p_over)
        g["miss"] = (g.actual.astype(float) - g.projection.astype(float)).abs()
        order = [STATS[k] for k in STATS if STATS[k] in set(g.stat_name)]
        rows += bytype.by_detail("Live", "Player props", g, "stat_name", "right", "conf", "miss", {v: v.lower() for v in STATS.values()},
                                 "The over/under side the bot leaned at the line matched the box score", order)
        c = g[g.conf >= 0.58]
        rows += bytype.by_detail("Live", "Player props · confident (58%+)", c, "stat_name", "right", "conf", "miss", {v: v.lower() for v in STATS.values()},
                                 "Same, only lines where the bot gave its side 58% or more", order)
    legs = bytype.slip_legs(SLIPS_FILE, STATS)
    if len(legs):
        rows += bytype.by_detail("Live", "Picker slip legs", legs, "stat", "right", "conf", None, "",
                                 "A leg the picker put in a placed slip hit")
    return bytype.frame(rows)


def market_inputs(log):
    """Graded lines with the bot's first chance and the market's no-vig chance of Over when it was first logged. Only real
    two-sided books count: on a thin one (buy/sell gap over MAX_BOOK_SPREAD) the midpoint is a placeholder, and fitting on
    those once pushed the weight to 1.0 (trust the bot fully) when the real books said 0.25."""
    d = log[log.result.isin(["OVER", "UNDER"]) & log.p_over0.notna() & log.over_price0.notna() & log.under_price0.notna()]
    d = d[real_book(d.over_price0.astype(float) + d.under_price0.astype(float) - 1)]
    return d.p_over0.astype(float), ((d.over_price0 + 1 - d.under_price0) / 2).astype(float), (d.result == "OVER").astype(float)


def clv_tab(log) -> pd.DataFrame:
    """Closing line value of the side the bot favoured when it first priced each line (pre-game prices only)."""
    d = log[log.p_over0.notna() & log.over_price0.notna() & log.under_price0.notna() & log.over_price.notna()].copy()
    # Real two-sided books only: a tight spread and a price between 5 and 95 cents (no placeholder quotes).
    spread0 = d.over_price0.astype(float) + d.under_price0.astype(float) - 1
    spread1 = d.over_price.astype(float) + d.under_price.astype(float) - 1
    d = d[(spread0 <= 0.06) & (spread1 <= 0.06) & d.over_price0.astype(float).between(0.05, 0.95)]
    if d.empty:
        return pd.DataFrame({"Note": ["No lines logged with both an entry and a closing price yet."]})
    over0, under0 = d.over_price0.astype(float), d.under_price0.astype(float)
    take_over = (d.p_over0 - over0) >= ((1 - d.p_over0) - under0)
    p0 = np.where(take_over, d.p_over0, 1 - d.p_over0)
    price0 = np.where(take_over, over0, under0)
    mid0 = ((over0 + 1 - under0) / 2).values
    close_mid = ((d.over_price.astype(float) + 1 - d.under_price.astype(float)) / 2).values
    entry_fair, close = np.where(take_over, mid0, 1 - mid0), np.where(take_over, close_mid, 1 - close_mid)
    won = np.where(d.result.isin(["OVER", "UNDER"]), np.where(take_over, d.result == "OVER", d.result == "UNDER"), np.nan)
    adj_over = blend(d.p_over0.astype(float), mid0, read_weight(MEMORY / "market_weight.json"))  # same anchoring as tune_rule
    t = clv_table(p0, price0, close, won, entry_fair, p_adj=np.where(take_over, adj_over, 1 - adj_over))
    return t if len(t) else pd.DataFrame({"Note": ["Not enough priced lines yet."]})


# ------------------------------------------------------------------- picker
def score_legs(proj, dists, inbox, tips, injuries, fb=None, board=None) -> pd.DataFrame:
    """Candidate legs with the model's chance for the better side, plus the matching Polymarket price."""
    pm, _ = props.polymarket_props()
    out_ids = set(injuries[injuries.status == "Out"].player_id) if len(injuries) else set()
    proj = proj[~proj.player_id.isin(out_ids)].assign(key=lambda d: d.player.map(norm_name))
    chances = Chances(proj, dists)
    rows = []

    w = read_weight(MEMORY / "market_weight.json")

    def leg(p, stat, line, source, pm_row):
        p_over = chances.over(p.name, stat, line)
        raw_over = p_over  # the bot's own number, before anchoring: the bet rule is judged on it
        # Slips multiply leg chances, so overconfidence compounds: anchor each leg to the market (or to an even line).
        mid = (pm_row.over_price + 1 - pm_row.under_price) / 2 if pm_row is not None else 0.5
        p_over = float(blend(p_over, mid, w))
        adj_over = p_over  # anchored: the bet rule judges the edge on this
        pick = "OVER" if p_over >= 0.5 else "UNDER"
        p_fb, muted = feedback.adjust_leg(max(p_over, 1 - p_over), stat, pick, fb or {})  # what graded results say about this stat and side
        if muted:
            return  # this group has kept running well under the bot's chance: out of new slips until it recovers
        p_over = p_fb if pick == "OVER" else 1 - p_fb
        price, pm_bet = np.nan, False
        if pm_row is not None:
            price = pm_row.over_price if pick == "OVER" else pm_row.under_price
            pm_bet = bool(bet_ok(raw_over if pick == "OVER" else 1 - raw_over, price, pm_row.over_price + pm_row.under_price - 1,
                                p_adj=adj_over if pick == "OVER" else 1 - adj_over))  # Polymarket stake only inside the bet rule
        rows.append({"game_id": str(p.game_id), "kickoff": tips.get(str(p.game_id), p.date + " 19:00"),
                     "player_id": p.player_id, "player": p.player, "team": p.team, "opp": p.opp, "stat": stat,
                     "line": float(line), "pick": pick, "p": max(p_over, 1 - p_over), "projection": float(p[stat]),
                     "source": source, "pm_line": pm_row.line if pm_row is not None else np.nan, "pm_price": price,
                     "pm_liquidity": pm_row.liquidity if pm_row is not None else np.nan,
                     "pm_market": "", "pm_bet": pm_bet, "note": ""})

    def nearest(p, stat, line):
        if pm.empty:
            return None
        m = pm[(pm.key == p.key) & (pm.stat == stat) & (pm.date == p.date)]
        m = m[(m.line - line).abs() <= max(1.0, 0.15 * line)]
        return None if m.empty else m.iloc[(m.line - line).abs().argmin()]

    for x in inbox.itertuples():
        stat = LABEL_TO_STAT.get(str(x.Stat).strip())
        try:
            line = float(str(x.Line).strip())
        except ValueError:
            continue
        hit = proj[(proj.key == norm_name(str(x.Player)))].sort_values("date")
        if stat and len(hit):
            p = hit.iloc[0]
            leg(p, stat, line, "Your board", nearest(p, stat, line))
    if not rows and board is not None and len(board):  # empty inbox: the real PrizePicks / Underdog boards (The Odds API)
        for r in board.itertuples():
            if r.ix not in proj.index:
                continue  # ruled out
            p = proj.loc[r.ix]
            leg(p, r.stat, r.Line, f"{r.Book} board", nearest(p, r.stat, r.Line))
        if rows:
            return pd.DataFrame(rows)
    if not rows and not pm.empty:  # no board either: the live Polymarket lines
        for r in pm.itertuples():
            if r.liquidity is None or r.liquidity < props.MIN_LIQUIDITY:
                continue
            if r.over_price + r.under_price - 1 > 0.06:
                continue  # a wide bid/ask gap is a placeholder book, not a price
            if not 0.35 <= (r.over_price + 1 - r.under_price) / 2 <= 0.65:
                continue  # only the near-even rung, where a real board's line would sit
            hit = proj[(proj.key == r.key) & (proj.date == r.date)]
            if hit.empty:
                continue
            p = hit.iloc[0]
            leg(p, r.stat, r.line, "Reference lines", r)
        legs = pd.DataFrame(rows)
        if len(legs):  # an edge this large against the market is more often model error than a real leg
            legs = legs[(legs.p - legs.pm_price).fillna(0) * 100 <= props.MAX_TRUSTED_EDGE]
        return legs
    return pd.DataFrame(rows)


def leg_results(legs, final, act):
    """'HIT' / 'MISS' / 'VOID' (did not play or push) per leg, or None while any game is unfinished."""
    out = []
    for l in legs:
        if str(l["game_id"]) not in final:
            return None
        k = (str(l["game_id"]), l["player_id"])
        if k not in act.index:
            out.append("VOID")
            continue
        a = float(np.nan_to_num(act.loc[k, l["stat"]]))
        out.append("VOID" if a == l["line"] else ("HIT" if (a > l["line"]) == (l["pick"] == "OVER") else "MISS"))
    return out


def legs_tab(legs) -> pd.DataFrame:
    if legs is None or legs.empty:
        return pd.DataFrame({"Note": ["No legs scored yet"]})
    l = legs.sort_values(["kickoff", "p"], ascending=[True, False])  # in the order the games start
    return pd.DataFrame({
        "Player": l.player, "Team": l.team, "Opp": l.opp, "Stat": l.stat.map(STATS), "Line": l.line, "Pick": l.pick,
        "Chance %": (100 * l.p).round(1), "Projection": l.projection.round(1), "Line Source": l.source,
        "Polymarket Line": l.pm_line, "Polymarket Price ¢": (100 * l.pm_price).round(1),
        "Tip-off (CT)": et_naive_to_ct(l.kickoff).values})


def build_feedback(log, slips) -> dict:
    """What the graded record tells the Picker (see core.feedback): per (stat, side) how often the bot's chance came true, and per
    risk tier how settled slips did against their predicted chance of a profit."""
    g = log[log.result.isin(["OVER", "UNDER"]) & log.p_over0.notna()].copy()
    side = np.where(g.p_over0.astype(float) >= 0.5, "OVER", "UNDER")
    g = g.assign(side=side, p=np.maximum(g.p_over0.astype(float), 1 - g.p_over0.astype(float)), y=(g.result == side).astype(float))
    fb = {"legs": feedback.leg_feedback(g, "stat", "side", "p", "y"), "tiers": feedback.tier_feedback(slips)}
    feedback.save(FEEDBACK_FILE, fb["legs"], fb["tiers"])
    core_slips.TIER_SCALE.clear()
    core_slips.TIER_SCALE.update(feedback.tier_scales(fb))
    return fb


def run_picker(proj, dists, injuries, inbox, stamp, log):
    slips = ensure_columns(load_csv(SLIPS_FILE))
    ledger = load_csv(LEDGER_FILE, LEDGER_COLS)
    final, act = final_games(), actuals()
    slips, ledger = settle_slips(slips, ledger, stamp, lambda legs: leg_results(legs, final, act))
    tips = tipoffs()
    now_et = datetime.now(ET).replace(tzinfo=None)
    fb = build_feedback(log, slips)
    board = None
    if inbox.empty and odds.configured():
        try:
            board = odds.board(proj)
        except Exception as ex:  # noqa: BLE001 - the board is extra; Polymarket lines still work
            print(f"Picker: app board skipped ({ex})")
    legs = score_legs(proj, dists, inbox, tips, injuries, fb, board)
    if len(legs):
        legs = legs[pd.to_datetime(legs.kickoff) > now_et]
    slips = refresh_proposals(slips, build_slips(legs), stamp, CURRENT_SEASON, 0)
    slips, ledger = place_proposals(slips, ledger, now_et, stamp)
    slips.to_csv(SLIPS_FILE, index=False, compression="gzip")
    ledger.to_csv(LEDGER_FILE, index=False, compression="gzip")
    print(f"Picker: {len(legs)} legs, {int((slips.status == 'proposed').sum())} proposed, "
          f"{int((slips.status == 'placed').sum())} placed, {int((slips.status == 'settled').sum())} settled; "
          + ", ".join(f"{p} ${balance(ledger, p):.2f}" for p in PLATFORMS))
    return slips, ledger, legs


def totals_tab() -> pd.DataFrame:
    """Totals vs Market: a pre-game form total (each team's recent scoring and the other team's recent points allowed, weighted to
    recent games) against ESPN's closing total, for every graded game from the 5th game of a team's season on."""
    from core import totals
    f = PROCESSED / "team_games.csv"
    if not f.exists():
        return totals.report(pd.DataFrame(columns=["line", "p_bot", "actual"]))
    t = pd.read_csv(f, dtype={"game_id": str})
    h = t[(t.home == 1) & (t.team_game_no >= 5) & t.total_line.notna() & t.total_pts.notna() & (t.played == True)]  # noqa: E712
    proj = (h.form_pts_for + h.opp_form_allowed) / 2 + (h.opp_form_scored + h.form_pts_against) / 2
    df = pd.DataFrame({"line": h.total_line, "p_bot": totals.p_over_normal(proj, h.total_line, 18.0), "actual": h.total_pts,
                       "group": h.season.map(lambda y: f"{int(y) - 1}-{str(int(y))[2:]} season"), "game": h.game_id, "book": True})
    return totals.report(df, note="The NBA bot prices its props off the sportsbook line and has no game-total model of its own, so "
                         "this tests a form total (recent scoring and points allowed, normal with sd 18) against the closing line, "
                         "priced at -110.")


# ------------------------------------------------------------------ sheets
styling.configure(
    tab_colors={**{t: styling.rgb(0.16, 0.45, 0.82) for t in ("Best Bets", "App Lines", "Props vs Polymarket", "Likely Overs", "Picker Slips")},
                **{t: styling.rgb(0.93, 0.55, 0.13) for t in ("Player Projections", "Games")},
                **{t: styling.rgb(0.45, 0.47, 0.52) for t in ("Overview", "Backtest", "Prop Accuracy", "Accuracy by Division", "Accuracy by Type", "Totals vs Market", "Model Comparison", "CLV Report", "Picker Feedback")}},
    frozen_cols={"Player Projections": 1, "App Lines": 1, "Props vs Polymarket": 1, "Likely Overs": 1, "Picker Slips": 2, "Picker Account": 2,
                 "Picker Legs": 1})


def publish_sheet(analysis, picker_tabs):
    """Write every tab to the Google Sheet (Lines Inbox values are never touched)."""
    sh = gsheets.open_sheet(SPREADSHEET_ID)
    tabs = {**analysis, **picker_tabs}
    write_picker_tabs(sh, tabs, INBOX_TAB, INBOX_COLS, SLIPS_TAB, list(STATS.values()))
    order = ["Overview", "Best Bets", "App Lines", "Sink or Swim Upsets", "Sink or Swim Players", "Props vs Polymarket", "Likely Overs", "Player Projections", "Games", SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB,
             ACCURACY_TAB, "Accuracy by Type", "Totals vs Market", "Accuracy by Division", "CLV Report", "Picker Feedback", "Backtest", "Model Comparison", INBOX_TAB]
    ids = {ws.title: ws.id for ws in sh.worksheets()}
    sh.batch_update({"requests": [{"updateSheetProperties": {"properties": {"sheetId": ids[n], "index": i},
                                                             "fields": "index"}} for i, n in enumerate(order) if n in ids]})
    print("Sheets: updated", ", ".join(tabs))


def main():
    stamp = now_utc().strftime("%Y-%m-%d %H:%M")
    load_rule(MEMORY / "bet_rule.json")  # the bet rule this bot tuned for itself, if it has earned one
    analysis, proj, dists, injuries = publish.build_tabs()
    log = grade(log_predictions(proj, dists, stamp))
    try:  # injury impact per stat, learned from graded lines (core.injury); the next run applies it
        from core import injury
        eff = injury.learn(log[log.result.isin(["OVER", "UNDER"])])
        injury.save(MEMORY / "injury_effect.json", eff)
        print("Learner: injury impact " + (", ".join(f"{k} {100 * e['effect']:+.0f}% ({e['n_listed']} listed)" for k, e in eff.items() if e["n_listed"]) or "waiting for listed players' graded lines"))
    except Exception as ex:  # noqa: BLE001
        print(f"Learner: injury impact skipped ({ex})")
    g = log[log.result.isin(["OVER", "UNDER"]) & log.p_over0.notna() & log.over_price0.notna() & log.under_price0.notna()]
    g = g.sort_values("first_logged", kind="stable")  # the tuner checks itself on the newest bets
    o, u = g.over_price0.astype(float), g.under_price0.astype(float)
    take = (g.p_over0 - o) >= ((1 - g.p_over0) - u)
    adj_over = blend(g.p_over0, (o + 1 - u) / 2, read_weight(MEMORY / "market_weight.json"))  # anchored to the book's midpoint
    tune_rule(MEMORY / "bet_rule.json", np.where(take, g.p_over0, 1 - g.p_over0), np.where(take, o, u),
              np.where(take, g.result == "OVER", g.result == "UNDER").astype(float), (o + u - 1).values,
              p_adj=np.where(take, adj_over, 1 - adj_over))
    log.to_csv(LOG_FILE, index=False, compression="gzip")
    pm, pk, y = market_inputs(log)
    w = weight(MEMORY / "market_weight.json", pm, pk, y)  # how far to trust the bot against the market (fitted, cautious)
    print(f"Learner: market weight {w:.2f} (graded lines: {len(y)})")
    configured = gsheets.sheets_configured(SPREADSHEET_ID)
    if configured:
        sh = gsheets.open_sheet(SPREADSHEET_ID)
        inbox = gsheets.read_tab(sh, INBOX_TAB)
        inbox = inbox if len(inbox) else pd.DataFrame(columns=INBOX_COLS)
    else:
        inbox = load_csv(LOCAL_INBOX, INBOX_COLS)
    slips, ledger, legs = run_picker(proj, dists, injuries, inbox, stamp, log)
    app_tab, bl = pd.DataFrame({"Note": ["App lines were skipped this run."]}), None
    try:  # PrizePicks / Underdog lines with the bot's Over/Under estimate; logged and graded like the Polymarket lines
        ch = Chances(proj, dists)
        app_tab = odds.tab(proj, ch, injuries)
        bl = odds.log_lines(proj, ch, stamp, actuals(), final_games())
    except Exception as ex:  # noqa: BLE001 - extra; never stop the run over it
        print(f"App lines: skipped ({ex})")
    acc = accuracy_tab(log)
    if bl is not None and "Note" not in acc:
        acc = pd.concat([acc, pd.DataFrame(odds.accuracy_rows(bl))], ignore_index=True)
    picker = {SLIPS_TAB: slips_tab(slips), ACCOUNT_TAB: account_tab(slips, ledger), LEGS_TAB: legs_tab(legs),
              ACCURACY_TAB: acc, "App Lines": app_tab, "Accuracy by Type": type_tab(log), "Totals vs Market": totals_tab(), "Accuracy by Division": division_tab(log), "CLV Report": clv_tab(log), "Picker Feedback": feedback.tab(feedback.load(FEEDBACK_FILE)),
              "Sink or Swim Upsets": upset.safe(upsets.build, stamp), "Sink or Swim Players": upset.safe(fades.build, stamp, label="Sink or Swim Players")}
    for name, df in {**analysis, **picker}.items():
        df.to_csv(OUTPUT / f"{name.lower().replace(' ', '_')}.csv", index=False)
    if configured:
        publish_sheet(analysis, picker)
    else:
        print("Sheets: not configured (set NBA_SPREADSHEET_ID and credentials); wrote CSVs to data/output")


if __name__ == "__main__":
    main()
