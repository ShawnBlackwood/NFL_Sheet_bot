"""Soccer live bot: collects results and fixtures, rates every team, predicts the next week's matches, logs each prediction before
kickoff, grades it after full time, and writes the Google Sheet.

    python live.py

Tabs: Overview, one tab per league (spreads and team totals for every match in the next week), Prediction Accuracy, Results, Backtest."""
import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import collector
import model
import upsets
from config import HORIZON_DAYS, LEAGUES, MEMORY, OUTPUT, SPREADSHEET_ID
from core import calibrate, gsheets, upset
from core.tz import CT

LOG = MEMORY / "pred_log.csv.gz"
CAL = MEMORY / "calibration.json"  # what graded picks taught the bot (core.calibrate)
LOG_COLS = ["id", "league", "date", "home", "away", "xg_home", "xg_away", "spread_pick", "spread_p", "tt_pick", "tt_p",
            "first_logged", "last_logged", "hs", "as_", "spread_hit", "tt_hit"]
pct = lambda x: round(100 * float(x), 1) if x == x else ""


def kickoff(utc):
    return pd.Timestamp(utc).tz_convert(CT).strftime("%a %b %-d, %-I:%M %p")


def predict(m, now):
    res = model.finished(m)
    m = m.copy()
    m["date"] = pd.to_datetime(m.date, utc=True)
    up = m[(m.state == "pre") & (m.date > now) & (m.date < now + pd.Timedelta(days=HORIZON_DAYS))].sort_values("date")
    out = []
    cal = calibrate.load(CAL)
    for lg in LEAGUES:
        games = up[up.league == lg]
        if games.empty:
            continue
        lam = model.fit(res, lg, now)
        if lam is None:
            continue
        for r in games.itertuples():
            lh, la = lam(r.home, r.away)
            raw = model.probs(lh, la)
            p = learned(raw, cal)  # shown and picked from: the raw chances corrected by what graded picks taught the bot
            sk, sp = model.pick(p, "spread")
            tk, tp = model.pick(p, "tt")
            ou = r.ou if r.ou == r.ou and r.ou else None
            p_over = calibrate.apply(1 - model.poisson.cdf(int(np.floor(ou)), lh + la), cal, "total goals") if ou else None
            # the log keeps the raw chance of each pick, so the learner always fits the model's own numbers
            out.append(dict(id=r.id, league=lg, date=r.date, home=r.home, away=r.away, xg_home=lh, xg_away=la, p=p,
                            spread_pick=sk, spread_p=raw[sk] if sk else sp, spread_p_shown=sp,
                            tt_pick=tk, tt_p=raw[tk] if tk else tp, tt_p_shown=tp, ou=ou, p_over=p_over, book=r.details))
    return out


def learned(raw, cal):
    """Spread and team-total chances corrected by the learned confidence scale of each kind (home and away sides stay complements)."""
    p = dict(raw)
    for k, v in raw.items():
        parts = k.split()
        if len(parts) == 2 and parts[0] in ("home", "away"):
            p[k] = calibrate.apply(v, cal, "spread" if parts[1][0] in "+-" else "team total")
    return p


def learn(log, bt_raw):
    """Fit the confidence scale of each kind of pick on every graded one, back-test and live (raw chances), for the next run."""
    hit = lambda x: x.map(lambda v: np.nan if pd.isna(v) else float(str(v) in ("True", "1.0", "1")))  # noqa: E731
    g = log[log.hs.notna()]
    frames = [bt_raw.assign(src="bt")] + ([g.assign(src="live")] if len(g) else [])
    d = pd.concat(frames, ignore_index=True)
    for c in ("xg_home", "xg_away", "hs", "as_", "spread_p", "tt_p"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    xg, act = d.xg_home + d.xg_away, d.hs + d.as_
    p_over = pd.Series(1 - model.poisson.cdf(2, xg), index=d.index)
    groups = {"spread": (d.spread_p, hit(d.spread_hit)), "team total": (d.tt_p, hit(d.tt_hit)),
              "total goals": (p_over, np.where(act.isna(), np.nan, (act > 2.5).astype(float)))}
    return calibrate.learn(CAL, groups)


def league_tab(preds):
    rows = []
    for x in preds:
        p, h, a = x["p"], x["home"], x["away"]
        fs = model.fair_spread(p)
        rows.append({
            "Kickoff (CT)": kickoff(x["date"]), "Home": h, "Away": a,
            "Exp Goals Home": round(x["xg_home"], 2), "Exp Goals Away": round(x["xg_away"], 2),
            "Exp Total": round(x["xg_home"] + x["xg_away"], 2),
            "Home Win %": pct(p["home_win"]), "Draw %": pct(p["draw"]), "Away Win %": pct(p["away_win"]),
            "Fair Spread (Home)": f"{fs:+g}",
            "Home -1.5 %": pct(p["home -1.5"]), "Home -0.5 %": pct(p["home -0.5"]),
            "Home +0.5 %": pct(p["home +0.5"]), "Home +1.5 %": pct(p["home +1.5"]),
            "Home O0.5 %": pct(p["home o0.5"]), "Home O1.5 %": pct(p["home o1.5"]), "Home O2.5 %": pct(p["home o2.5"]),
            "Away O0.5 %": pct(p["away o0.5"]), "Away O1.5 %": pct(p["away o1.5"]), "Away O2.5 %": pct(p["away o2.5"]),
            "Book Total": x["ou"] or "", "Over Book Total %": pct(x["p_over"]) if x["p_over"] is not None else "",
            "Book Favourite": x["book"] if isinstance(x["book"], str) else "",
            "Spread Pick": model.label(x["spread_pick"], h, a) if x["spread_pick"] else "",
            "Spread Pick %": pct(x["spread_p_shown"]),
            "Team Total Pick": model.label(x["tt_pick"], h, a) if x["tt_pick"] else "",
            "Team Total Pick %": pct(x["tt_p_shown"]),
        })
    return pd.DataFrame(rows)


def best_bets_tab(preds, now, days=3, top=30):
    """The strongest model picks (learned chances) across every league in the next few days: kickoff order, best first within a slot.
    Soccer has no live price feed here, so these are the model's own picks, not edges against a market."""
    soon = now + pd.Timedelta(days=days)
    rows = []
    for x in preds:
        if not (now < x["date"] <= soon):
            continue
        for kind, key, pr in (("Spread (goal line)", x["spread_pick"], x["spread_p_shown"]), ("Team total", x["tt_pick"], x["tt_p_shown"])):
            if key:
                rows.append({"_t": x["date"], "Tip (CT)": kickoff(x["date"]), "Pick": model.label(key, x["home"], x["away"]),
                             "Type": kind, "Chance %": pct(pr), "League": LEAGUES[x["league"]], "Match": f"{x['away']} at {x['home']}",
                             "Fair Price ¢": round(100 * pr, 1)})
    if not rows:
        return pd.DataFrame({"Note": [f"No picks in the next {days} days."]})
    d = pd.DataFrame(rows).nlargest(top, "Chance %")
    return d.sort_values(["_t", "Chance %"], ascending=[True, False]).drop(columns="_t").reset_index(drop=True)


def update_log(preds, m, now):
    log = pd.read_csv(LOG, dtype={"id": str}) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame([{k: (x[k] if k != "date" else x["date"].isoformat()) for k in
                         ["id", "league", "date", "home", "away", "xg_home", "xg_away", "spread_pick", "spread_p", "tt_pick", "tt_p"]}
                        for x in preds])
    if len(new):
        new["last_logged"] = stamp
        first = dict(zip(log.id, log.first_logged))
        new["first_logged"] = new.id.map(first).fillna(stamp)
        # a match already graded or kicked off keeps its pre-kickoff prediction
        keep = log[~log.id.isin(new.id)]
        log = pd.concat([keep, new.reindex(columns=LOG_COLS)], ignore_index=True)
    # grade finished matches
    fin = model.finished(m).set_index("id")
    for i, r in log.iterrows():
        if r.id in fin.index and pd.isna(r.hs):
            g = fin.loc[r.id]
            log.loc[i, ["hs", "as_"]] = [g.hs, g.as_]
            if isinstance(r.spread_pick, str):
                log.loc[i, "spread_hit"] = float(model.grade(r.spread_pick, g.hs, g.as_))
            if isinstance(r.tt_pick, str):
                log.loc[i, "tt_hit"] = float(model.grade(r.tt_pick, g.hs, g.as_))
    log.to_csv(LOG, index=False)
    return log


def accuracy_tabs(log):
    g = log[log.hs.notna()].copy()
    rows = []
    for lg, name in [(None, "All leagues")] + list(LEAGUES.items()):
        d = g if lg is None else g[g.league == lg]
        s, t = d[d.spread_pick.notna()], d[d.tt_pick.notna()]
        hit = lambda x: x.astype(str).isin(["True", "1.0", "1"]).mean() if len(x) else np.nan
        rows.append({"League": name, "Matches Graded": len(d),
                     "Spread Picks": len(s), "Spread Hit %": pct(hit(s.spread_hit)), "Avg Spread Pick Chance %": pct(s.spread_p.mean()) if len(s) else "",
                     "Team Total Picks": len(t), "Team Total Hit %": pct(hit(t.tt_hit)), "Avg Team Total Pick Chance %": pct(t.tt_p.mean()) if len(t) else ""})
    acc = pd.DataFrame(rows)
    recent = g.sort_values("date", ascending=False).head(300)
    res = pd.DataFrame({
        "Kickoff (CT)": [kickoff(d) for d in recent.date], "League": recent.league.map(LEAGUES),
        "Match": recent.home + " vs " + recent.away, "Score": recent.hs.astype(int).astype(str) + "-" + recent.as_.astype(int).astype(str),
        "Spread Pick": [model.label(k, h, a) if isinstance(k, str) else "" for k, h, a in zip(recent.spread_pick, recent.home, recent.away)],
        "Spread Result": recent.spread_hit.map(lambda v: "" if pd.isna(v) else ("HIT" if str(v) in ("True", "1.0") else "MISS")),
        "Team Total Pick": [model.label(k, h, a) if isinstance(k, str) else "" for k, h, a in zip(recent.tt_pick, recent.home, recent.away)],
        "Team Total Result": recent.tt_hit.map(lambda v: "" if pd.isna(v) else ("HIT" if str(v) in ("True", "1.0") else "MISS")),
    })
    return acc, res


def backtest_rows(m):
    res = model.finished(m)
    return pd.concat([model.backtest(res, lg) for lg in LEAGUES if (res.league == lg).sum() > 60], ignore_index=True)


SPREAD_DESC = {"-0.5": "Win (-0.5)", "+0.5": "Win or draw (+0.5)", "-1.5": "Win by 2+ (-1.5)", "+1.5": "Lose by 1 at most (+1.5)",
               "-2.5": "Win by 3+ (-2.5)", "+2.5": "Lose by 2 at most (+2.5)"}  # words first: a cell starting with + or - is read as a formula


def type_rows(d, sample):
    """Accuracy by prediction type for graded matches d (xg_home, xg_away, hs, as_, spread_pick/_p/_hit, tt_pick/_p/_hit)."""
    from core import bytype
    if d.empty:
        return []
    d = d.copy()
    for c in ("xg_home", "xg_away", "hs", "as_", "spread_p", "tt_p"):
        d[c] = d[c].astype(float)
    pr = [model.probs(h, a) for h, a in zip(d.xg_home, d.xg_away)]
    res = np.where(d.hs > d.as_, "home_win", np.where(d.hs == d.as_, "draw", "away_win"))
    best = [max(("home_win", "draw", "away_win"), key=p.get) for p in pr]
    rows = [bytype.row(sample, "Outcome", "Match result (home / draw / away)", [float(b == r) for b, r in zip(best, res)],
                       [p[b] for p, b in zip(pr, best)], means="The most likely of home win, draw or away win happened")]
    hit = lambda x: x.map(lambda v: np.nan if pd.isna(v) else float(str(v) in ("True", "1.0", "1")))  # noqa: E731
    s = d[d.spread_pick.notna()].assign(right=lambda x: hit(x.spread_hit),
                                        line=lambda x: x.spread_pick.str.split().str[-1].map(lambda v: SPREAD_DESC.get(v, v)))
    rows += bytype.by_detail(sample, "Spread (goal line)", s, "line", "right", "spread_p", order=[v for v in SPREAD_DESC.values() if v in set(s.line)],
                             all_label="All spread picks", means="The spread pick covered (the picked side and line, after full time)")
    xg, act = d.xg_home + d.xg_away, d.hs + d.as_
    p_over = [1 - model.poisson.cdf(2, x) for x in xg]
    rows.append(bytype.row(sample, "Total goals", "Over/under 2.5", bytype.lean_right(p_over, (act > 2.5).astype(float)),
                           np.maximum(p_over, 1 - np.asarray(p_over)), (act - xg).abs(), "goals",
                           "The side of 2.5 goals the bot leaned matched the final; miss = goals off the expected total"))
    t = d[d.tt_pick.notna()].assign(right=lambda x: hit(x.tt_hit),
                                    line=lambda x: x.tt_pick.str.split().str[-1].map(lambda v: ("Over " if v[0] == "o" else "Under ") + v[1:]))
    rows += bytype.by_detail(sample, "Team total", t, "line", "right", "tt_p", all_label="All team-total picks",
                             order=sorted(set(t.line), key=lambda v: (v.split()[1], v)), means="The team-total pick hit")
    rows.append(bytype.row(sample, "Team total", "Team goals vs expected goals", miss=pd.concat([(d.hs - d.xg_home).abs(), (d.as_ - d.xg_away).abs()]),
                           unit="goals", means="How far each team's goals were from its expected goals"))
    return rows


def type_tab(log, bt_raw):
    from core import bytype
    g = log[log.hs.notna()]
    return bytype.frame(type_rows(g, "Live") + type_rows(bt_raw, "Back-test"))


def backtest_tab(bt):
    rows = []
    for lg, d in [("All leagues", bt)] + [(LEAGUES[k], v) for k, v in bt.groupby("league")]:
        s, t = d[d.spread_hit.notna()], d[d.tt_hit.notna()]
        rows.append({"League": lg, "Matches": len(d),
                     "Score Error, Model": round(d.ll.mean(), 3), "Score Error, League Average": round(d.ll_base.mean(), 3),
                     "Spread Picks": len(s), "Spread Hit %": pct(s.spread_hit.astype(float).mean()), "Avg Spread Pick Chance %": pct(s.spread_p.mean()),
                     "Team Total Picks": len(t), "Team Total Hit %": pct(t.tt_hit.astype(float).mean()), "Avg Team Total Pick Chance %": pct(t.tt_p.mean())})
    return pd.DataFrame(rows)


def overview(now, preds, bt):
    built = now.astimezone(CT).strftime("%Y-%m-%d %H:%M CT")
    allrow = bt.iloc[0] if len(bt) else None
    items = [
        ("Sheet", f"Soccer prototype · built {built}"),
        ("What it is", "A goals model for " + ", ".join(LEAGUES.values()) + ". Every match in the next week, with the spread (goal line) "
         "and team-total chances, plus one spread pick and one team-total pick per match. Each league has its own tab."),
        ("How it predicts", "Each team gets an attack and a defence rating, and each league a home advantage, from every result since July 2025 "
         "(a result 150 days old counts half). The two expected-goals figures give every scoreline's chance, and those give the spread and "
         "team-total chances. Lineups and injuries are not used yet."),
        ("Spread columns", "Home -0.5 = home team wins. Home +0.5 = home team wins or draws. Home -1.5 = home team wins by 2+. "
         "Home +1.5 = home team loses by at most 1. Away chances are the other side: Away +1.5 = 100 - Home -1.5."),
        ("Picks", "On each match the most likely spread side and the most likely team-total side whose chance is 55-80%. "
         "Safer sides pay too little to be worth listing. Picks are logged before kickoff and graded after full time."),
        ("Back-test", (f"Weekly re-fits since Sep 2026 on {int(allrow['Matches'])} matches: spread picks hit {allrow['Spread Hit %']}% "
                       f"(the model expected {allrow['Avg Spread Pick Chance %']}%), team-total picks {allrow['Team Total Hit %']}% "
                       f"(expected {allrow['Avg Team Total Pick Chance %']}%). See Backtest.") if allrow is not None else "not run"),
        ("Caution", "Not yet checked against bookmaker prices: a pick at a heavy price can still be a bad bet. Book Total and Book Favourite "
         "come from ESPN where it shows them."),
        ("Matches this week", str(len(preds))),
    ]
    return pd.DataFrame(items, columns=["Item", "Detail"])


ACCOUNT_FILE = MEMORY / "bet_account.csv.gz"
BOOK_MARGIN = 0.03  # no live price feed for soccer: each pick is bought at the bot's own fair price plus a typical book margin


def run_account(preds, m, now):
    """The $10 Bet Account: settle finished bets, then buy the strongest pick of each match starting within 24 hours."""
    from core import bet_account
    stamp = now.strftime("%Y-%m-%d %H:%M")
    acct = bet_account.load(ACCOUNT_FILE)
    fin = model.finished(m).set_index("id")

    def grade(r):
        if str(r.game_id) not in fin.index:
            return None
        g = fin.loc[str(r.game_id)]
        return "WIN" if model.grade(json.loads(r.spec)["key"], g.hs, g.as_) else "LOSS"

    acct = bet_account.settle(acct, grade, stamp)
    rows = []
    for x in preds:
        picks = [(k, p) for k, p in ((x["spread_pick"], x["spread_p_shown"]), (x["tt_pick"], x["tt_p_shown"])) if k]
        if not picks:
            continue
        k, p = max(picks, key=lambda kp: kp[1])
        rows.append({"bet_id": f"{x['id']}:{k}", "league": LEAGUES[x["league"]], "game_id": str(x["id"]),
                     "pick": f"{x['away']} at {x['home']} · {model.label(k, x['home'], x['away'])}", "spec": {"key": k},
                     "price": min(p + BOOK_MARGIN, 0.97), "chance": p, "tip_utc": x["date"].isoformat(),
                     # no market price to measure an edge against, so confidence is the bot's own chance: 60% -> 0, 85%+ -> 1
                     "conf": float(np.clip((p - 0.60) / 0.25, 0.0, 1.0))})
    cands = pd.DataFrame(rows).sort_values("chance", ascending=False) if rows else None
    acct = bet_account.place(acct, cands, stamp, now)
    acct.to_csv(ACCOUNT_FILE, index=False, compression="gzip")
    return bet_account.tab(acct, f"no live soccer prices here, so each pick is bought at the bot's fair price plus a {100 * BOOK_MARGIN:.0f}¢ "
                                 "book margin: the account only grows if the picks win more often than the bot said")


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    m = collector.collect()
    preds = predict(m, now)
    log = update_log(preds, m, now)
    tabs = {}
    bt_raw = backtest_rows(m)
    bt = backtest_tab(bt_raw)
    tabs["Overview"] = overview(now, preds, bt)
    tabs["Best Bets"] = best_bets_tab(preds, now)
    tabs["Bet Account"] = run_account(preds, m, now)
    tabs["Sink or Swim Upsets"] = upset.safe(upsets.build, m, preds, now.strftime("%Y-%m-%d %H:%M"), kickoff,
                                             label="Sink or Swim Upsets")
    for lg, name in LEAGUES.items():
        df = league_tab([x for x in preds if x["league"] == lg])
        if not len(df):
            df = pd.DataFrame({"Kickoff (CT)": ["No matches in the next week"]})
        tabs[name] = df
    tabs["Prediction Accuracy"], tabs["Results"] = accuracy_tabs(log)
    tabs["Accuracy by Type"] = type_tab(log, bt_raw)
    cal = learn(log, bt_raw)
    tabs["Learning"] = calibrate.tab(cal)
    tabs["Backtest"] = bt
    for n, df in tabs.items():
        df.to_csv(OUTPUT / f"{n.replace(' ', '_').lower()}.csv", index=False)
    if gsheets.sheets_configured(SPREADSHEET_ID):
        sh = gsheets.open_sheet(SPREADSHEET_ID)
        gsheets.write_tabs(sh, tabs)
        # remove the blank default tab
        for ws in sh.worksheets():
            if ws.title in ("Sheet1",) and len(sh.worksheets()) > 1:
                sh.del_worksheet(ws)
        print(f"Sheets: wrote {len(tabs)} tabs")
    else:
        print("Sheets: not configured; wrote CSVs to data/output")


if __name__ == "__main__":
    main()
