"""Soccer live bot: collects results and fixtures, rates every team, predicts the next week's matches, logs each prediction before
kickoff, grades it after full time, and writes the Google Sheet.

    python live.py

Tabs: Overview, one tab per league (spreads and team totals for every match in the next week), Prediction Accuracy, Results, Backtest."""
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import collector
import model
from config import HORIZON_DAYS, LEAGUES, MEMORY, OUTPUT, SPREADSHEET_ID
from core import gsheets
from core.tz import CT

LOG = MEMORY / "pred_log.csv.gz"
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
    for lg in LEAGUES:
        games = up[up.league == lg]
        if games.empty:
            continue
        lam = model.fit(res, lg, now)
        if lam is None:
            continue
        for r in games.itertuples():
            lh, la = lam(r.home, r.away)
            p = model.probs(lh, la)
            sk, sp = model.pick(p, "spread")
            tk, tp = model.pick(p, "tt")
            ou = r.ou if r.ou == r.ou and r.ou else None
            p_over = (1 - model.poisson.cdf(int(np.floor(ou)), lh + la)) if ou else None
            out.append(dict(id=r.id, league=lg, date=r.date, home=r.home, away=r.away, xg_home=lh, xg_away=la, p=p,
                            spread_pick=sk, spread_p=sp, tt_pick=tk, tt_p=tp, ou=ou, p_over=p_over, book=r.details))
    return out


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
            "Spread Pick %": pct(x["spread_p"]),
            "Team Total Pick": model.label(x["tt_pick"], h, a) if x["tt_pick"] else "",
            "Team Total Pick %": pct(x["tt_p"]),
        })
    return pd.DataFrame(rows)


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
                log.loc[i, "spread_hit"] = model.grade(r.spread_pick, g.hs, g.as_)
            if isinstance(r.tt_pick, str):
                log.loc[i, "tt_hit"] = model.grade(r.tt_pick, g.hs, g.as_)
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


def backtest_tab(m):
    res = model.finished(m)
    bt = pd.concat([model.backtest(res, lg) for lg in LEAGUES if (res.league == lg).sum() > 60], ignore_index=True)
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


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    m = collector.collect()
    preds = predict(m, now)
    log = update_log(preds, m, now)
    tabs = {}
    bt = backtest_tab(m)
    tabs["Overview"] = overview(now, preds, bt)
    for lg, name in LEAGUES.items():
        df = league_tab([x for x in preds if x["league"] == lg])
        if not len(df):
            df = pd.DataFrame({"Kickoff (CT)": ["No matches in the next week"]})
        tabs[name] = df
    tabs["Prediction Accuracy"], tabs["Results"] = accuracy_tabs(log)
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
