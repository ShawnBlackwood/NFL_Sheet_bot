"""College basketball live bot: builds every tab, logs each prediction before the game, grades it from the final period scores, tracks closing
line value against Polymarket, and writes the Google Sheet.

    python run_all.py && python live.py

Tabs (CBB = men's, two halves; WCBB = women's, four quarters):
  <league> Full Game        every game in the next 3 days: expected points, fair spread, fair total, win chance
  CBB Halves / WCBB Quarters & Halves   the same for each half (and quarter), one row per game and segment
  Games vs Polymarket       moneylines, spreads and totals priced against the model, anchored to the market
  Prediction Accuracy, CLV Report, Backtest, Overview"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import markets
import model
import core.market as core_market
import upsets
from config import HORIZON_DAYS, LEAGUES, MEMORY, OUTPUT, PROCESSED, SPREADSHEET_ID
from core import calibrate, gsheets, styling, upset
from core.market import best_bets_tab, blend, clv_table, load_rule, read_weight, tune_rule, weight
from markets import ET
from core.tz import CT

LOG_FILE = MEMORY / "pred_log.csv.gz"
SIDES_FILE = MEMORY / "market_sides.csv.gz"  # every Polymarket spread and total line the bot priced, first seen before the tip
SIDES_COLS = ["league", "game_id", "kind", "line", "p_bot0", "market0", "first_logged", "result"]
LOG_COLS = ["league", "game_id", "segment", "date", "home", "away", "tip_utc", "margin0", "total0", "p_home0", "margin", "total", "p_home",
            "market_home0", "market_home", "first_logged", "last_logged", "act_margin", "act_total"]


def now_utc():
    return datetime.now(timezone.utc)


def tip_label(utc):
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(CT).strftime("%a %-I:%M %p")


def fair_spread(margin):
    """The home team's fair spread as books write it: negative when the home team is favoured."""
    return -np.round(margin * 2) / 2


# ------------------------------------------------------------------ tabs
def game_tab(pred, league):
    d = pred[(pred.segment == "Full Game") & (pred.league == league)].sort_values(["start_utc", "game_id"])
    if d.empty:
        return pd.DataFrame({"Note": ["No upcoming games in the next few days."]})
    return pd.DataFrame({"Date": d.date, "Tip (CT)": d.start_utc.map(tip_label), "Away": d.away, "Home": d.home,
                         "Venue": np.where(d.neutral == 1, "Neutral", "Home court"),
                         "Rank Away": d.rank_a.where(d.rank_a < 99).astype("Int64"), "Rank Home": d.rank_h.where(d.rank_h < 99).astype("Int64"),
                         "Exp Pts Away": d.pts_away.round(1), "Exp Pts Home": d.pts_home.round(1),
                         "Fair Spread (Home)": fair_spread(d.margin), "Fair Total": (np.round(d.total * 2) / 2),
                         "Home Win %": (100 * d.p_home).round(1), "Away Win %": (100 * (1 - d.p_home)).round(1),
                         "Likely Winner": np.where(d.p_home >= 0.5, d.home, d.away),
                         "Close Game %": (100 * close_chance(d.margin, d.sd_margin)).round(1), "Game Type": game_type(close_chance(d.margin, d.sd_margin))})


CLOSE_PTS = 5  # a "close game": decided by 5 points or fewer


def close_chance(margin, sd):
    """Chance the final margin is CLOSE_PTS or fewer either way, from the expected margin and its error size (last season's)."""
    from scipy.stats import norm
    m, s = np.asarray(margin, float), np.asarray(sd, float)
    return norm.cdf((CLOSE_PTS + 0.5 - m) / s) - norm.cdf((-CLOSE_PTS - 0.5 - m) / s)


def game_type(p):
    """Close: about a 7-point favourite or less; Competitive: about 7-14; Lopsided: bigger (with college error sizes, even a pick'em
    game is decided by 5 or fewer only about a third of the time)."""
    p = np.asarray(p, float)
    return np.where(p >= 0.28, "Close", np.where(p >= 0.18, "Competitive", "Lopsided"))


def segment_tab(pred, league):
    d = pred[(pred.league == league) & (pred.segment != "Full Game")].copy()
    if d.empty:
        return pd.DataFrame({"Note": ["No upcoming games in the next few days."]})
    order = {s: i for i, s in enumerate(LEAGUES[league]["segments"])}
    d["_o"] = d.segment.map(order)
    d = d.sort_values(["start_utc", "game_id", "_o"])
    return pd.DataFrame({"Date": d.date, "Tip (CT)": d.start_utc.map(tip_label), "Game": d.away + " at " + d.home, "Segment": d.segment,
                         "Exp Pts Away": d.pts_away.round(1), "Exp Pts Home": d.pts_home.round(1),
                         "Fair Spread (Home)": fair_spread(d.margin), "Fair Total": (np.round(d.total * 2) / 2),
                         "Home Lead %": (100 * d.p_home).round(1), "Away Lead %": (100 * (1 - d.p_home)).round(1),
                         "Leader": np.where(d.p_home >= 0.5, d.home, d.away)})


LEAN_MIN = 0.70  # women's model leans: games where the bot gives one side at least this chance


def league_bets_tab(edges, league_label):
    e = edges[edges.League == league_label] if len(edges) and "League" in edges else pd.DataFrame()
    return best_bets_tab(e, lambda x: x.Game + " · " + x.Market, 3000, core_market.rule_note())


def wcbb_bets_tab(edges, pred):
    """Women's Polymarket books are usually too thin for the bet rule, so under any rule bets this tab also lists the model's
    strongest leans (no Polymarket edge claimed): the side the bot gives at least LEAN_MIN to win, with its fair spread and total."""
    bets = league_bets_tab(edges, "WCBB")
    bets = bets.assign(Type="Polymarket bet") if "Pick" in bets else pd.DataFrame()
    d = pred[(pred.segment == "Full Game") & (pred.league == "wcbb")].copy()
    d["p_fav"] = np.maximum(d.p_home, 1 - d.p_home)
    d = d[d.p_fav >= LEAN_MIN].sort_values(["start_utc", "p_fav"], ascending=[True, False])
    if len(d):
        fav = np.where(d.p_home >= 0.5, d.home, d.away)
        spread = np.round(np.abs(d.margin) * 2) / 2
        leans = pd.DataFrame({
            "Tip (CT)": d.start_utc.map(tip_label).values,
            "Pick": [f"{a} at {h} · {f} to win (fair spread {f} -{s:g}, fair total {t:g})"
                     for a, h, f, s, t in zip(d.away, d.home, fav, spread, np.round(d.total * 2) / 2)],
            "Chance %": (100 * d.p_fav).round(1).values, "Type": "Model lean (no Polymarket price)"})
        bets = pd.concat([bets, leans], ignore_index=True)
    if bets.empty:
        return pd.DataFrame({"Note": [core_market.rule_note() + " No women's game has a side the bot gives 70% or more either."]})
    cols = ["Tip (CT)", "Pick", "Price ¢", "Chance %", "Edge (pts)", "Pays per $1", "Expected Return per $1", "Liquidity $", "Type"]
    return bets.reindex(columns=cols)


def overview_tab(bt):
    c, w = bt[bt.League == "CBB"].set_index("Segment"), bt[bt.League == "WCBB"].set_index("Segment")
    rows = [
        ["Sheet", f"College basketball · built {datetime.now(CT):%Y-%m-%d %H:%M} CT · Division I, men's (CBB) and women's (WCBB)"],
        ["What it is", "Team-level only: expected points for each side, then the fair spread, fair total and winner for the full game and for each "
                       "segment (CBB: two halves; WCBB: four quarters and the two halves). No player props."],
        ["", ""],
        ["Ratings", "Every team has an offence and a defence rating (points above or below average) updated after each game from the score against "
                    "what the ratings expected, so a big win over a weak team moves little. College teams play very uneven schedules, so raw "
                    "averages mislead. Ratings carry over almost fully between seasons (team quality persists)."],
        ["Segments", "A gradient-boosted model predicts each team's points in each half (CBB) or quarter (WCBB) and the full game from the ratings, "
                     "recent form, rest, venue (neutral court or not) and AP rank. Spread, total and winner follow from the margin and total, "
                     "with error sizes measured on last season (so every line can be priced, not just the fair one)."],
        ["Back-test (2026-27, unseen games)", f"Full game: CBB picks {c.loc['Full Game', 'Winner right %']}% of winners, margin miss {c.loc['Full Game', 'Margin miss']} "
                                              f"vs {c.loc['Full Game', 'Margin miss (naive)']} for a naive guess; WCBB {w.loc['Full Game', 'Winner right %']}% and "
                                              f"{w.loc['Full Game', 'Margin miss']} vs {w.loc['Full Game', 'Margin miss (naive)']}. Totals improve only modestly "
                                              f"({c.loc['Full Game', 'Total miss']} vs {c.loc['Full Game', 'Total miss (naive)']} for CBB). Many games are mismatches, so "
                                              "winner accuracy overstates what beating a sportsbook takes; compare with Polymarket in Games vs Polymarket."],
        ["Close Game %", "Full Game tabs: the chance the game is decided by 5 points or fewer either way, from the expected margin and the model's "
                         "error size. Even a pick'em college game lands within 5 only about a third of the time, so: Close = 28%+ (roughly a "
                         "7-point favourite or less), Competitive = 18-28% (about 7-14), Lopsided = under 18%. A high chance on a big underdog's "
                         "spread (\"No\" on the favourite covering a small line) is not a close-game sign; it mostly means the favourite should win."],
        ["", ""],
        ["Games vs Polymarket", "Polymarket's moneyline, spread and total prices for both leagues against the model, with the bot's chance moved only part "
                                "of the way from the market toward the model (weight learned from graded games, cautious until there is history). "
                                "Edges over 8 points before anchoring are flagged: usually a model miss, thin ratings early in the season, or a team match. "
                                "Polymarket lists full games only, so halves and quarters have no market to compare."],
        ["Prediction Accuracy", "Every prediction is logged before the game and graded from the final period scores: winner right %, margin and total error."],
        ["CLV Report", "Did Polymarket's price move toward the side the bot favoured after it first priced the game?"],
        ["Important", "Early-season ratings are thin (few games). Check injuries and lineups, and only bet what you can afford to lose."],
    ]
    return pd.DataFrame(rows, columns=["Item", "Detail"])


# ----------------------------------------------------------- learner
def log_predictions(pred, edges_all, stamp):
    log = pd.read_csv(LOG_FILE, low_memory=False) if LOG_FILE.exists() else pd.DataFrame(columns=LOG_COLS)
    for c in LOG_COLS:
        if c not in log:
            log[c] = np.nan
    log["game_id"], log["tip_utc"] = log.game_id.astype(str), log.tip_utc.astype(object)
    mk = {}
    if len(edges_all):
        for e in edges_all[edges_all.Market.str.startswith("Moneyline")].to_dict("records"):
            mk.setdefault(str(e["game_id"]), []).append((e["Market"].split(": ")[1], e["Market %"] / 100))
    key = {(r.league, r.game_id, r.segment): i for i, r in zip(log.index, log.itertuples())}
    now = now_utc()
    new = []
    for r in pred.itertuples():
        if datetime.fromisoformat(r.start_utc.replace("Z", "+00:00")) <= now:
            continue  # pre-game only: the last price seen before the tip is the closing price
        market = np.nan
        if r.segment == "Full Game":
            market = next((p for n, p in mk.get(r.game_id, []) if markets.overlap(n, r.home) > markets.overlap(n, r.away)), np.nan)
        k = (r.league, r.game_id, r.segment)
        if k in key:
            i = key[k]
            if pd.isna(log.loc[i, "act_margin"]):
                log.loc[i, ["margin", "total", "p_home", "last_logged", "tip_utc"]] = [r.margin, r.total, r.p_home, stamp, r.start_utc]
                if market == market:
                    log.loc[i, "market_home"] = market
                    if pd.isna(log.loc[i, "market_home0"]):
                        log.loc[i, "market_home0"] = market
        else:
            new.append({"league": r.league, "game_id": r.game_id, "segment": r.segment, "date": r.date, "home": r.home, "away": r.away,
                        "tip_utc": r.start_utc, "margin0": r.margin, "total0": r.total, "p_home0": r.p_home, "margin": r.margin, "total": r.total,
                        "p_home": r.p_home, "market_home0": market, "market_home": market, "first_logged": stamp, "last_logged": stamp})
    return pd.concat([log, pd.DataFrame(new)], ignore_index=True)[LOG_COLS] if new else log[LOG_COLS]


def grade(log):
    for league in LEAGUES:
        d = model.load(league)
        d = d[d.played == True].set_index(d[d.played == True].game_id.astype(str))  # noqa: E712
        defs, base = model.segment_defs(league), model.base_targets(league)
        sub = log[(log.league == league) & log.act_margin.isna()]
        for i, r in sub.iterrows():
            if r.game_id not in d.index:
                continue
            g = d.loc[r.game_id]
            ah = sum(g[base[p][0]] for p in defs[r.segment])
            aa = sum(g[base[p][1]] for p in defs[r.segment])
            log.loc[i, ["act_margin", "act_total"]] = [ah - aa, ah + aa]
    return log


def accuracy_tab(log) -> pd.DataFrame:
    g = log[log.act_margin.notna()]
    if g.empty:
        return pd.DataFrame({"Note": ["Nothing graded yet. Every prediction is logged before the game, then graded from the final period scores "
                                      "as games finish; this tab fills in then."]})
    rows = []
    for (lg, seg), d in g.groupby(["league", "segment"], sort=False):
        d = d[d.act_margin != 0]
        won = (d.act_margin > 0).astype(float)
        m = d[d.market_home0.notna()]
        rows.append({"League": LEAGUES[lg]["label"], "Segment": seg, "Graded": len(d),
                     "Winner right %": round(100 * np.mean((d.p_home0 > 0.5) == (won == 1)), 1),
                     "Margin miss": round(float((d.act_margin - d.margin0).abs().mean()), 2),
                     "Total miss": round(float((d.act_total - d.total0).abs().mean()), 2),
                     "Bot Brier": round(float(((d.p_home0 - won) ** 2).mean()), 4),
                     "Polymarket Brier": round(float(((m.market_home0 - (m.act_margin > 0).astype(float)) ** 2).mean()), 4) if len(m) else np.nan})
    return pd.DataFrame(rows)


def conference_tab(log) -> pd.DataFrame:
    """Full-game winners right % (and margin miss), men's and women's, by conference tier (FBS Power / Group of 5 / FCS and other
    Division I, from each conference's football level) and by conference. A game counts for both teams' groups."""
    from core import divisions
    from config import CURRENT_SEASON
    g = log[(log.segment == "Full Game") & log.act_margin.notna() & (log.act_margin != 0)].copy()
    if g.empty:
        return pd.DataFrame({"Note": ["Nothing graded yet."]})
    g["right"] = ((g.p_home0 > 0.5) == (g.act_margin > 0)).astype(float)
    g["conf"] = np.maximum(g.p_home0, 1 - g.p_home0)
    parts = []
    for lg in LEAGUES:
        conf_of = divisions.college_conferences(LEAGUES[lg]["espn"], CURRENT_SEASON)
        if not conf_of:
            print(f"Conference tab: could not load {lg} conferences")
            continue
        t = divisions.table(g[g.league == lg], ["home", "away"], {f"{LEAGUES[lg]['label']} winners right": ("right", "conf")},
                            divisions.college_groups(conf_of))
        if "Note" not in t.columns:
            parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Note": ["Nothing graded yet."]})


def log_sides(edges_all, log, stamp):
    """Remember the first pre-game Polymarket spread line (home side) and total line the bot priced for each game, with the bot's
    chance of the home side covering / the over, then grade them from the final score (result 1/0, a push stays empty)."""
    sides = pd.read_csv(SIDES_FILE, dtype={"game_id": str}) if SIDES_FILE.exists() else pd.DataFrame(columns=SIDES_COLS)
    # Spread sides logged before the Dec 6, 2026 fix could have the bot's chance for the wrong team (markets.py read the teams in
    # the moneyline's order): drop the ones that show it, a near-certain bot chance on a line the market called close.
    flipped = (sides.kind == "spread") & (sides.first_logged.astype(str) < "2026-12-06") & \
        ((sides.p_bot0 < 0.05) | (sides.p_bot0 > 0.95)) & sides.market0.between(0.3, 0.7)
    if flipped.any():
        print(f"Sides: dropped {int(flipped.sum())} spread lines logged with the teams swapped")
        sides = sides[~flipped].reset_index(drop=True)
    have = set(zip(sides.league, sides.game_id.astype(str), sides.kind, sides.line.astype(float)))
    teams = {(r.league, str(r.game_id)): (r.home, r.away) for r in log[log.segment == "Full Game"].itertuples()}
    key_of = {v["label"]: k for k, v in LEAGUES.items()}
    new = []
    if len(edges_all):
        for e in edges_all[edges_all._type.isin(["spreads", "totals"])].to_dict("records"):
            lg, gid, p = key_of.get(e["League"]), str(e["game_id"]), e["Bot Chance %"] / 100
            mkt = e["Market %"] / 100
            if e["_type"] == "totals":
                line = float(e["Market"].split(":")[0].split()[-1])
                p_over, m_over = (p, mkt) if e["Market"].endswith("Over") else (1 - p, 1 - mkt)
                rec = (lg, gid, "total", line, p_over, m_over)
            else:
                team, hcp = e["Market"][len("Spread: "):].rsplit(" ", 1)
                home, away = teams.get((lg, gid), (None, None))
                if home is None:
                    continue
                is_home = markets.overlap(team, home) >= markets.overlap(team, away)
                line = float(hcp) if is_home else -float(hcp)  # the home team's handicap
                rec = (lg, gid, "spread", line, p if is_home else 1 - p, mkt if is_home else 1 - mkt)
            if rec[0] and (rec[0], rec[1], rec[2], rec[3]) not in have:
                have.add((rec[0], rec[1], rec[2], rec[3]))
                new.append(dict(zip(SIDES_COLS, [*rec, stamp, np.nan])))
    if new:
        sides = pd.concat([sides, pd.DataFrame(new)], ignore_index=True)
    fin = {(r.league, str(r.game_id)): (r.act_margin, r.act_total) for r in log[(log.segment == "Full Game") & log.act_margin.notna()].itertuples()}
    for i, r in sides[sides.result.isna()].iterrows():
        k = (r.league, str(r.game_id))
        if k not in fin:
            continue
        m, t = fin[k]
        v = (m + float(r.line)) if r.kind == "spread" else (t - float(r.line))
        sides.loc[i, "result"] = np.nan if v == 0 else float(v > 0)
    sides.to_csv(SIDES_FILE, index=False, compression="gzip")
    return sides


def type_tab(log, sides) -> pd.DataFrame:
    """Accuracy by prediction type, men's and women's: winners, spreads, totals and team totals for every segment, plus the sides
    of Polymarket's spread and total lines (full game). Spread and total misses are points off the final."""
    from core import bytype
    rows = []
    g = log[log.act_margin.notna()].copy()
    segs = ["Full Game", "1st Half", "2nd Half", "Q1", "Q2", "Q3", "Q4"]
    for lg, info in LEAGUES.items():
        d = g[g.league == lg]
        sd = sides[(sides.league == lg) & sides.result.notna()] if len(sides) else sides
        if d.empty and (sd is None or sd.empty):
            continue
        L = info["label"]
        order = [x for x in segs if x in set(d.segment)]
        d = d.assign(win=bytype.lean_right(d.p_home0, np.where(d.act_margin == 0, np.nan, (d.act_margin > 0).astype(float))),
                     conf=np.maximum(d.p_home0, 1 - d.p_home0), m_miss=(d.act_margin - d.margin0).abs(), t_miss=(d.act_total - d.total0).abs())
        for seg in order:
            x = d[d.segment == seg]
            rows.append(bytype.row("Live", "Outcome", f"{L} · {seg}", x.win, x.conf,
                                   means="The team the bot gave over 50% won the segment (tied segments are left out)"))
        if len(sd) and (sd.kind == "spread").any():
            s = sd[sd.kind == "spread"]
            p = s.p_bot0.astype(float)
            rows.append(bytype.row("Live", "Spread", f"{L} · vs Polymarket line", bytype.lean_right(p, s.result), np.maximum(p, 1 - p),
                                   means="The side of Polymarket's spread the bot gave over 50% covered"))
        for seg in order:
            x = d[d.segment == seg]
            rows.append(bytype.row("Live", "Spread", f"{L} · {seg} margin", miss=x.m_miss, unit="points",
                                   means="How far the bot's margin was from the final margin"))
        if len(sd) and (sd.kind == "total").any():
            s = sd[sd.kind == "total"]
            p = s.p_bot0.astype(float)
            rows.append(bytype.row("Live", "Total points", f"{L} · vs Polymarket line", bytype.lean_right(p, s.result),
                                   np.maximum(p, 1 - p), means="The over/under side of Polymarket's total the bot gave over 50% hit"))
        for seg in order:
            x = d[d.segment == seg]
            rows.append(bytype.row("Live", "Total points", f"{L} · {seg} total", miss=x.t_miss, unit="points",
                                   means="How far the bot's total was from the final total"))
        for seg in order:
            x = d[d.segment == seg]
            tt = pd.concat([((x.total0 + x.margin0) / 2 - (x.act_total + x.act_margin) / 2).abs(),
                            ((x.total0 - x.margin0) / 2 - (x.act_total - x.act_margin) / 2).abs()])
            rows.append(bytype.row("Live", "Team total", f"{L} · {seg}", miss=tt, unit="points",
                                   means="How far each team's predicted points were from its final points"))
    rank = {"Outcome": 0, "Spread": 1, "Total points": 2, "Team total": 3}
    rows = sorted([r for r in rows if r], key=lambda r: rank.get(r["Prediction Type"], 9))  # stable: men's before women's in each type
    return bytype.frame(rows)


def totals_tab(log, sides) -> pd.DataFrame:
    """Totals vs Market: the bot's chance of the Over on every pre-game Polymarket total line it priced, against Polymarket's own
    price, graded on the final score (men's and women's, each game counted once in the verdicts)."""
    from core import totals
    t = sides[sides.kind == "total"] if len(sides) else sides
    if not len(t):
        return totals.report(pd.DataFrame(columns=["line", "p_bot", "actual"]))
    fin = log[(log.segment == "Full Game") & log.act_total.notna()].drop_duplicates(["league", "game_id"])
    act = {(r.league, str(r.game_id)): r.act_total for r in fin.itertuples()}
    df = pd.DataFrame({"line": t.line, "p_bot": t.p_bot0, "p_mkt": t.market0,
                       "actual": [act.get((lg, str(g))) for lg, g in zip(t.league, t.game_id)],
                       "group": t.league.map(lambda k: LEAGUES[k]["label"]), "game": t.league + t.game_id.astype(str), "book": False})
    return totals.report(df, note="Every pre-game Polymarket total line the bot priced, at the no-vig price it first saw. "
                         "Several lines from one game count as one game in the verdicts.")


def clv_tab(log) -> pd.DataFrame:
    d = log[(log.segment == "Full Game") & log.market_home0.notna() & log.market_home.notna()]
    if d.empty:
        return pd.DataFrame({"Note": ["No games logged with both an entry and a closing Polymarket price yet."]})
    take_home = (d.p_home0 - d.market_home0) >= 0
    p0 = np.where(take_home, d.p_home0, 1 - d.p_home0)
    entry = np.where(take_home, d.market_home0, 1 - d.market_home0)
    close = np.where(take_home, d.market_home, 1 - d.market_home)
    won = np.where(d.act_margin.notna(), np.where(take_home, d.act_margin > 0, d.act_margin < 0), np.nan)
    # weekly; the log keeps midpoints, so those stand in for prices (half the buy/sell gap cheaper than a real buy)
    d_ord = np.argsort(d.first_logged.astype(str).values, kind="stable") if "first_logged" in d else np.arange(len(d))
    adj = blend(p0, entry, read_weight(MEMORY / "market_weight.json"))
    tune_rule(MEMORY / "bet_rule.json", p0[d_ord], entry[d_ord], won[d_ord], p_adj=adj[d_ord])
    t = clv_table(p0, entry, close, won, entry, p_adj=adj)
    return t if len(t) else pd.DataFrame({"Note": ["Not enough priced games yet."]})


# ------------------------------------------------------------------ sheet
styling.configure(
    tab_colors={**{t: styling.rgb(0.16, 0.45, 0.82) for t in ("CBB Best Bets", "WCBB Best Bets", "CBB Full Game", "WCBB Full Game", "Games vs Polymarket")},
                **{t: styling.rgb(0.93, 0.55, 0.13) for t in ("CBB Halves", "WCBB Quarters & Halves")},
                **{t: styling.rgb(0.45, 0.47, 0.52) for t in ("Overview", "Backtest", "Prediction Accuracy", "Accuracy by Type", "Totals vs Market", "Accuracy by Conference", "CLV Report", "Learning")}},
    frozen_cols={"CBB Full Game": 4, "WCBB Full Game": 4, "CBB Halves": 3, "WCBB Quarters & Halves": 3, "Games vs Polymarket": 3})
ORDER = ["Overview", "Sink or Swim Upsets", "Bet Account", "CBB Best Bets", "CBB Full Game", "CBB Halves", "WCBB Best Bets", "WCBB Full Game", "WCBB Quarters & Halves", "Games vs Polymarket", "Prediction Accuracy",
         "Accuracy by Type", "Totals vs Market", "Accuracy by Conference", "CLV Report", "Learning", "Backtest"]


def learn_winners(log, sides=None):
    """Fit the confidence scale of the winner chance for each league and segment on every graded game (raw first-logged chances),
    and of the Polymarket spread chances ("<league> · sides") on the graded spread lines logged since the Dec 6, 2026 team-order fix."""
    g = log[log.act_margin.notna() & (log.act_margin != 0)]
    groups = {f"{LEAGUES[lg]['label']} · {seg}": (d.p_home0.astype(float), (d.act_margin > 0).astype(float))
              for (lg, seg), d in g.groupby(["league", "segment"]) if lg in LEAGUES}
    if sides is not None and len(sides):
        s = sides[(sides.kind == "spread") & sides.result.notna() & (sides.first_logged.astype(str) >= "2026-12-06")]
        groups.update({f"{LEAGUES[lg]['label']} · sides": (d.p_bot0.astype(float), d.result.astype(float))
                       for lg, d in s.groupby("league") if lg in LEAGUES})
    return calibrate.learn(MEMORY / "calibration.json", groups)


def learning_tab(cal):
    rows = [calibrate.weight_row(k, MEMORY / f) for k, f in (("Polymarket moneylines", "market_weight.json"),
            ("Polymarket spreads", "market_weight_spread.json"), ("Polymarket totals", "market_weight_total.json"))]
    rule = MEMORY / "bet_rule.json"
    if rule.exists():
        rows.append({"Learned from": "Graded bets", "Kind": "bet rule", "Setting": "tuned bet rule", "Value": np.nan,
                     "Effect": "the price band and edge band this bot bets in, tuned on its own graded bets"})
    return calibrate.tab(cal, rows)


ACCOUNT_FILE = MEMORY / "bet_account.csv.gz"


def run_account(edges_all, log, stamp):
    """The $10 Bet Account: settle finished bets from the graded log, then buy the Best Bets (both leagues) starting within 24 hours."""
    from core import bet_account
    acct = bet_account.load(ACCOUNT_FILE)
    key_of = {v["label"]: k for k, v in LEAGUES.items()}
    full = log[log.segment == "Full Game"]
    fin = {(r.league, str(r.game_id)): (r.home, r.away, r.act_margin, r.act_total) for r in full[full.act_margin.notna()].itertuples()}

    def grade(r):
        g = fin.get((key_of.get(r.league), str(r.game_id)))
        if g is None:
            return None
        home, away, margin, total = g
        spec = json.loads(r.spec)
        mk = spec["market"]
        if spec["kind"] == "totals":
            line = float(mk.split(":")[0].split()[-1])
            v = (total - line) if mk.endswith("Over") else (line - total)
        else:
            team, hcp = (mk[len("Moneyline: "):], 0.0) if spec["kind"] == "moneyline" else mk[len("Spread: "):].rsplit(" ", 1)
            is_home = markets.overlap(team, home) >= markets.overlap(team, away)
            v = (margin if is_home else -margin) + float(hcp)
        return "PUSH" if v == 0 else ("WIN" if v > 0 else "LOSS")

    acct = bet_account.settle(acct, grade, stamp)
    if len(edges_all) and "Bet?" in edges_all:
        e = edges_all[edges_all["Bet?"].eq("Bet") & (edges_all["Liquidity $"].fillna(0) >= 3000)]
        e = e.sort_values("Edge (pts)", ascending=False).drop_duplicates("game_id")
        cands = pd.DataFrame({"bet_id": e.League + ":" + e.game_id.astype(str) + ":" + e.Market, "league": e.League,
                              "game_id": e.game_id.astype(str), "pick": e.Game + " · " + e.Market,
                              "spec": [{"kind": k, "market": m} for k, m in zip(e._type, e.Market)],
                              "price": e["Price ¢"] / 100, "chance": e["Adjusted Chance %"] / 100, "tip_utc": e.tip_utc})
        acct = bet_account.place(acct, cands, stamp, pd.Timestamp(now_utc()))
    acct.to_csv(ACCOUNT_FILE, index=False, compression="gzip")
    return bet_account.tab(acct, "bought at the Polymarket ask price shown on the Best Bets tab")


def main():
    stamp = now_utc().strftime("%Y-%m-%d %H:%M")
    load_rule(MEMORY / "bet_rule.json")  # the bet rule this bot tuned for itself, if it has earned one
    bt = pd.read_csv(PROCESSED / "backtest.csv")
    frames, edge_frames = [], []
    cutoff = (datetime.now(ET) + pd.Timedelta(days=HORIZON_DAYS)).date().isoformat()
    for league in LEAGUES:
        p = model.project(league)
        p = p[p.date <= cutoff] if len(p) else p
        frames.append(p)
        edge_frames.append(markets.edges(league, p[p.segment == "Full Game"]) if len(p) else pd.DataFrame())
    pred = pd.concat(frames, ignore_index=True)
    edges_all = pd.concat([e for e in edge_frames if len(e)], ignore_index=True) if any(len(e) for e in edge_frames) else pd.DataFrame()
    log = grade(log_predictions(pred, edges_all, stamp))
    log.to_csv(LOG_FILE, index=False, compression="gzip")
    sides = log_sides(edges_all, log, stamp)
    g = log[(log.segment == "Full Game") & log.act_margin.notna() & log.market_home0.notna()]
    w = weight(MEMORY / "market_weight.json", g.p_home0, g.market_home0, (g.act_margin > 0).astype(float))
    print(f"Learner: market weight {w:.2f} (graded games with a Polymarket price: {len(g)})")
    # spreads and totals learn their own weight from the graded Polymarket lines the bot priced (market_sides), the moneyline weight
    # standing in until there is history; markets.edges uses them from the next run
    sd = sides[sides.result.notna()] if len(sides) else sides
    for kind, path in (("spread", "market_weight_spread.json"), ("total", "market_weight_total.json")):
        k = sd[sd.kind == kind] if len(sd) else sd
        weight(MEMORY / path, k.p_bot0 if len(k) else [], k.market0 if len(k) else [], k.result if len(k) else [], default=w)
    # winner chances: each league and segment learns how far to trust its own chances from its graded games; the sheet shows the
    # learned chance, the log keeps the raw one
    cal = learn_winners(log, sides)
    if len(edges_all):  # the sheet shows the learned spread chance; market_sides keeps the raw one
        lab = {v["label"]: k for k, v in LEAGUES.items()}
        for lg, i in edges_all[edges_all._type == "spreads"].groupby("League").groups.items():
            if lg in lab:
                edges_all.loc[i, "Bot Chance %"] = (100 * calibrate.apply(edges_all.loc[i, "Bot Chance %"].to_numpy(float) / 100,
                                                                           cal, f"{lg} · sides")).round(1)
    shown = pred.copy()
    for (lg, seg), i in shown.groupby(["league", "segment"]).groups.items():
        shown.loc[i, "p_home"] = calibrate.apply(shown.loc[i, "p_home"].to_numpy(float), cal, f"{LEAGUES[lg]['label']} · {seg}")
    pred = shown
    e_tab = (edges_all.drop(columns=["game_id", "tip_utc", "_type", "Market %"]) if len(edges_all)
             else pd.DataFrame({"Note": ["No live Polymarket college basketball prices matched an upcoming game right now."]}))
    tabs = {"Overview": overview_tab(bt), "CBB Full Game": game_tab(pred, "cbb"), "CBB Halves": segment_tab(pred, "cbb"),
            "WCBB Full Game": game_tab(pred, "wcbb"), "WCBB Quarters & Halves": segment_tab(pred, "wcbb"),
            "CBB Best Bets": league_bets_tab(edges_all, "CBB"), "WCBB Best Bets": wcbb_bets_tab(edges_all, pred),
            "Games vs Polymarket": e_tab, "Prediction Accuracy": accuracy_tab(log), "Accuracy by Type": type_tab(log, sides), "Totals vs Market": totals_tab(log, sides), "Accuracy by Conference": conference_tab(log), "CLV Report": clv_tab(log),
            "Learning": learning_tab(cal), "Backtest": bt, "Sink or Swim Upsets": upset.safe(upsets.build, stamp),
            "Bet Account": run_account(edges_all, log, stamp)}
    for name, df in tabs.items():
        df.to_csv(OUTPUT / f"{name.lower().replace(' ', '_').replace('&', 'and')}.csv", index=False)
    if gsheets.sheets_configured(SPREADSHEET_ID):
        sh = gsheets.open_sheet(SPREADSHEET_ID)
        gsheets.write_tabs(sh, tabs)
        old = [ws for ws in sh.worksheets() if ws.title == "Best Bets"]  # split into CBB Best Bets and WCBB Best Bets
        if old:
            sh.del_worksheet(old[0])
        ids = {ws.title: ws.id for ws in sh.worksheets()}
        sh.batch_update({"requests": [{"updateSheetProperties": {"properties": {"sheetId": ids[n], "index": i}, "fields": "index"}}
                                      for i, n in enumerate(ORDER) if n in ids]})
        print("Sheets: updated", ", ".join(tabs))
    else:
        print("Sheets: not configured (set CBB_SPREADSHEET_ID and credentials); wrote CSVs to data/output")


if __name__ == "__main__":
    main()
