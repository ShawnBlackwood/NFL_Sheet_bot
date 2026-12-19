"""One run of the tennis bot: refresh results and the schedule, rebuild the ratings from every finished match, price the matches of the
next few days, log those predictions (the pre-match copy is kept), grade the finished ones, learn from the graded record and write
the Google Sheet (or CSVs in data/output when no sheet is set up)."""
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import BACKTEST_START, HORIZON_DAYS, MEMORY, OUTPUT, SPREADSHEET_ID
import collector
import model
from core import calibrate, gsheets
from core.tz import tip_label

LOG = MEMORY / "pred_log.csv.gz"
CAL = MEMORY / "calibration.json"
KINDS = {"winner": "Match winner", "sets": "Set spread", "total": "Total games", "games": "Game spread"}
LOG_COLS = ["id", "tour", "date", "tournament", "round", "surface", "best_of", "p1", "p2", "p1_win", "exp_total", "fair_total",
            "fair_spread", "fav", "winner_pick", "winner_p", "sets_pick", "sets_p", "total_pick", "total_p", "games_pick", "games_p",
            "logged_at", "result", "score", "winner_hit", "sets_hit", "total_hit", "games_hit"]


def american(p):
    """Fair price for a chance (no book margin)."""
    if not 0 < p < 1:
        return ""
    return f"{-round(100 * p / (1 - p)):d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p):d}"


def pct(p):
    return round(100 * float(p), 1)


def predict(m, R, now, cal):
    up = m[(m.state == "pre") & m.p1.notna() & m.p2.notna() & ~m.p1.astype(str).str.contains("TBD|Qualifier", case=False)
           & ~m.p2.astype(str).str.contains("TBD|Qualifier", case=False)].copy()
    when = pd.to_datetime(up.date, utc=True)
    up = up[(when >= now - pd.Timedelta(hours=3)) & (when <= now + pd.Timedelta(days=HORIZON_DAYS))]
    out = []
    for _, r in up.iterrows():
        surf = collector.surface(r.tournament)
        bo = model.best_of(r)
        p3 = R.chance(r.p1, r.p2, surf)
        mk = model.markets(p3, r.tour, surf, bo, R.totals_tilt(r.p1, r.p2, bo))
        pk = model.picks(mk, r.p1, r.p2, bo)
        p1w = calibrate.apply(mk["p"], cal, "winner")
        fav = r.p1 if p1w >= 0.5 else r.p2
        x = dict(id=str(r.id), tour=r.tour, date=r.date, tournament=r.tournament, round=r["round"], surface=surf, best_of=bo,
                 p1=r.p1, p2=r.p2, p1_win=p1w, exp_total=pk["exp_total"], fair_total=pk["fair_total"],
                 fair_spread=pk["fair_spread"], fav=pk["fav"], winner_pick=fav, winner_p=max(p1w, 1 - p1w),
                 elo1=R.r.get(r.p1, model.ELO_START), elo2=R.r.get(r.p2, model.ELO_START),
                 n1=R.n.get(r.p1, 0), n2=R.n.get(r.p2, 0), total_dist=mk["total"])
        for k in ("sets", "total", "games"):
            a, line, p = pk[k]
            p = calibrate.apply(p, cal, k)
            unit = "sets" if k == "sets" else "games"
            x[f"{k}_pick"] = f"{a} {line:.1f} {unit}" if k == "total" else f"{a} {line:+.1f} {unit}"
            x[f"{k}_p"] = p
        out.append(x)
    return out


def tour_tab(preds, tour):
    rows = []
    for x in sorted((p for p in preds if p["tour"] == tour), key=lambda p: p["date"]):
        ft = x["fair_total"]
        rows.append({"Start (CT)": tip_label(x["date"]), "Tournament": x["tournament"], "Round": x["round"], "Surface": x["surface"],
                     "Best of": x["best_of"], "Player 1": x["p1"], "Player 2": x["p2"], "P1 Win %": pct(x["p1_win"]),
                     "P1 Fair": american(x["p1_win"]), "P2 Fair": american(1 - x["p1_win"]),
                     "Set Pick": x["sets_pick"], "Set %": pct(x["sets_p"]),
                     "Fair Total": ft, "Exp Games": round(x["exp_total"], 1),
                     f"Over Fair-1 %": pct(model.p_over(x["total_dist"], ft - 1)),
                     f"Over Fair+1 %": pct(model.p_over(x["total_dist"], ft + 1)),
                     "Total Pick": x["total_pick"], "Total %": pct(x["total_p"]),
                     "Fair Game Spread": f"{x['fav']} {x['fair_spread']:+.1f}", "Game Pick": x["games_pick"], "Game %": pct(x["games_p"]),
                     "P1 Elo": round(x["elo1"]), "P2 Elo": round(x["elo2"]), "P1 Matches": x["n1"], "P2 Matches": x["n2"]})
    if not rows:
        return pd.DataFrame({"Start (CT)": [f"No {tour} singles matches scheduled in the next {HORIZON_DAYS} days (draws appear a day "
                                            "or two ahead; the season restarts in late December)"]})
    return pd.DataFrame(rows)


def best_bets_tab(preds, top=40):
    rows = []
    for x in preds:
        for k, label in KINDS.items():
            p = x[f"{k}_p"]
            if p < 0.55:
                continue
            rows.append({"Start (CT)": tip_label(x["date"]), "Tour": x["tour"], "Match": f"{x['p1']} vs {x['p2']}",
                         "Tournament": x["tournament"], "Market": label, "Pick": x[f"{k}_pick"], "Bot %": pct(p),
                         "Fair Price": american(p), "Bet If Price Better Than": american(max(p - 0.04, 0.01)),
                         "_low": min(x["n1"], x["n2"]) < 10})
    if not rows:
        return pd.DataFrame({"Note": ["No matches priced yet."]})
    df = pd.DataFrame(rows).sort_values("Bot %", ascending=False).head(top)
    df["Note"] = np.where(df.pop("_low"), "a player has under 10 rated matches: treat with care", "")
    return df.reset_index(drop=True)


def update_log(preds, m, now):
    log = pd.read_csv(LOG, dtype={"id": str}) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame([{**{k: x[k] for k in LOG_COLS if k in x}, "logged_at": stamp} for x in preds], columns=LOG_COLS)
    started = set(m[m.state != "pre"].id.astype(str))
    # keep the pre-match prediction: replace a logged row only while its match has not started
    keep = log[~log.id.isin(new.id) | log.id.isin(started)]
    new = new[~new.id.isin(keep.id)]
    log = pd.concat([keep, new], ignore_index=True)
    res = m.set_index(m.id.astype(str))
    for i, r in log[log.result.isna()].iterrows():
        if r.id not in res.index:
            continue
        g = res.loc[r.id]
        if g.status in ("STATUS_RETIRED", "STATUS_WALKOVER", "STATUS_CANCELED", "STATUS_ABANDONED"):
            log.loc[i, ["result", "score"]] = ["void (" + g.status.split("_")[1].lower() + ")", g.score]
            continue
        if g.status != "STATUS_FINAL" or str(g.winner) not in ("1", "2", "1.0", "2.0"):
            continue
        w = int(float(g.winner))
        pk = {"winner": (r.winner_pick, r.winner_p)}
        for k in ("sets", "total", "games"):
            parts = str(r[f"{k}_pick"]).rsplit(" ", 2)
            pk[k] = (parts[0], float(parts[1]), r[f"{k}_p"])
        gr = model.grade_row(pk, r.p1, r.p2, w, int(g.g1), int(g.g2), int(g.s1), int(g.s2))
        log.loc[i, "result"] = (r.p1 if w == 1 else r.p2) + " won"
        log.loc[i, "score"] = g.score
        for k in KINDS:
            log.loc[i, f"{k}_hit"] = gr[f"{k}_hit"]
    log.to_csv(LOG, index=False, compression="gzip")
    return log


def accuracy_rows(d, sample):
    rows = []
    for k, label in KINDS.items():
        if f"{k}_hit" not in d:
            continue
        g = d[pd.to_numeric(d[f"{k}_hit"], errors="coerce").notna()]
        if not len(g):
            continue
        hit = pd.to_numeric(g[f"{k}_hit"])
        p = pd.to_numeric(g[f"{k}_p"])
        rows.append({"Sample": sample, "Market": label, "Graded": len(g), "Right %": pct(hit.mean()), "Bot Said %": pct(p.mean()),
                     "Strong Picks (65%+)": int((p >= 0.65).sum()),
                     "Strong Right %": pct(hit[p >= 0.65].mean()) if (p >= 0.65).any() else np.nan})
    return rows


def results_tab(log):
    g = log[log.result.notna()].copy()
    if not len(g):
        return pd.DataFrame({"Note": ["Nothing graded yet; finished matches the bot priced show up here."]})
    g = g.sort_values("date", ascending=False).head(300)
    hitword = lambda v: "" if pd.isna(v) or v == "" else ("HIT" if float(v) == 1 else "MISS")  # noqa: E731
    return pd.DataFrame({"Date (CT)": [tip_label(x) for x in g.date], "Tour": g.tour, "Tournament": g.tournament,
                         "Match": g.p1 + " vs " + g.p2, "Result": g.result, "Score": g.score,
                         "Winner Pick": g.winner_pick, "Winner": g.winner_hit.map(hitword),
                         "Set Pick": g.sets_pick, "Sets": g.sets_hit.map(hitword),
                         "Total Pick": g.total_pick, "Total": g.total_hit.map(hitword),
                         "Game Pick": g.games_pick, "Games": g.games_hit.map(hitword)})


def backtest_tab(bt):
    if not len(bt):
        return pd.DataFrame({"Note": ["No back-test yet."]})
    bt = bt.copy()
    bt["conf"] = np.maximum(bt.p1_win, 1 - bt.p1_win)
    bt["right"] = np.where(bt.p1_win >= 0.5, bt.y, 1 - bt.y)
    rows = [{"Group": "All matches", "Detail": f"since {BACKTEST_START}", "Matches": len(bt), "Right %": pct(bt.right.mean()),
             "Bot Said %": pct(bt.conf.mean())}]
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        g = bt[(bt.conf >= lo) & (bt.conf < hi)]
        rows.append({"Group": "Winner confidence", "Detail": f"{int(100 * lo)}-{min(100, int(100 * hi))}%", "Matches": len(g),
                     "Right %": pct(g.right.mean()) if len(g) else np.nan, "Bot Said %": pct(g.conf.mean()) if len(g) else np.nan})
    for col in ("tour", "surface", "best_of"):
        for v, g in bt.groupby(col):
            rows.append({"Group": {"tour": "Tour", "surface": "Surface", "best_of": "Best of"}[col], "Detail": str(v), "Matches": len(g),
                         "Right %": pct(g.right.mean()), "Bot Said %": pct(g.conf.mean())})
    t = bt.g1 + bt.g2
    rows.append({"Group": "Total games", "Detail": "average miss (games)", "Matches": len(bt),
                 "Right %": np.nan, "Bot Said %": np.nan, "Value": round(float((t - bt.exp_total).abs().mean()), 2)})
    return pd.DataFrame(rows)


def ratings_tab(R, m, now):
    recent = now - pd.Timedelta(days=365)
    tour_of = pd.concat([m[["p1", "tour"]].rename(columns={"p1": "p"}), m[["p2", "tour"]].rename(columns={"p2": "p"})]) \
        .drop_duplicates("p").set_index("p").tour
    rows = []
    for p, r in R.r.items():
        last = R.last.get(p)
        if last is None or pd.Timestamp(last) < recent or R.n.get(p, 0) < 10:
            continue
        rows.append({"Tour": tour_of.get(p, ""), "Player": p, "Elo": round(r), "Hard": round(R.rs.get((p, "Hard"), r)),
                     "Clay": round(R.rs.get((p, "Clay"), r)), "Grass": round(R.rs.get((p, "Grass"), r)), "Matches": R.n.get(p, 0),
                     "Totals Tilt (games)": round(R.tilt.get(p, 0.0) * R.tn.get(p, 0) / (R.tn.get(p, 0) + model.TILT_PRIOR), 2),
                     "Last Match": str(last)[:10]})
    if not rows:
        return pd.DataFrame({"Note": ["No ratings yet."]})
    df = pd.DataFrame(rows).sort_values(["Tour", "Elo"], ascending=[True, False])
    return df.groupby("Tour").head(100).reset_index(drop=True)


def learn(log, bt):
    """Fit each market's confidence scale on every graded pick (back-test and live) for the next run."""
    frames = [bt] + ([log[log.result.notna()]] if len(log) else [])
    d = pd.concat(frames, ignore_index=True)
    groups = {}
    for k in KINDS:
        if f"{k}_p" in d:
            groups[k] = (pd.to_numeric(d[f"{k}_p"], errors="coerce"), pd.to_numeric(d[f"{k}_hit"], errors="coerce"))
    return calibrate.learn(CAL, groups)


def overview(now, m, preds, bt, log):
    fin = model.finished(m)
    g = bt.dropna(subset=["winner_hit"]) if "winner_hit" in bt else bt.iloc[:0]
    right = np.where(bt.p1_win >= 0.5, bt.y, 1 - bt.y).mean() if len(bt) else np.nan
    rows = [("Last run (CT)", tip_label(now.isoformat())),
            ("Matches stored", f"{len(m)} ({len(fin)} finished singles since 2024)"),
            ("Matches priced (next days)", len(preds)),
            ("Winner accuracy, back-test", f"{pct(right)}% of {len(bt)} matches since {BACKTEST_START}" if len(bt) else ""),
            ("Live graded", int(log.result.notna().sum()) if len(log) else 0),
            ("How it works", "Surface Elo for the winner; a point-by-point serve model fitted to that chance prices set spreads, "
                             "total games and game spreads. 'Fair' prices have no book margin: only bet when the app's price beats "
                             "the bot's chance by about 4 points."),
            ("Coverage", "ATP and WTA tour-level singles that ESPN lists (Grand Slams, Masters/1000s, 500s, most 250s). "
                         "No Challengers/ITF: players coming up from those have few rated matches.")]
    return pd.DataFrame(rows, columns=["Item", "Value"])


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    m = collector.collect()
    R, bt = model.run_history(m, collector.surface, BACKTEST_START)
    cal = calibrate.load(CAL)
    preds = predict(m, R, now, cal)
    log = update_log(preds, m, now)
    cal = learn(log, bt)
    tabs = {"Overview": overview(now, m, preds, bt, log), "Best Bets": best_bets_tab(preds),
            "ATP": tour_tab(preds, "ATP"), "WTA": tour_tab(preds, "WTA"), "Results": results_tab(log)}
    acc = accuracy_rows(log[log.result.notna()], "Live") + accuracy_rows(bt, "Back-test (last 120 days for line markets)")
    tabs["Prediction Accuracy"] = pd.DataFrame(acc) if acc else pd.DataFrame({"Note": ["Nothing graded yet."]})
    tabs["Learning"] = calibrate.tab(cal)
    tabs["Backtest"] = backtest_tab(bt)
    tabs["Ratings"] = ratings_tab(R, m, now)
    for n, df in tabs.items():
        df.to_csv(OUTPUT / f"{n.replace(' ', '_').lower()}.csv", index=False)
    if gsheets.sheets_configured(SPREADSHEET_ID):
        sh = gsheets.open_sheet(SPREADSHEET_ID)
        gsheets.write_tabs(sh, tabs)
        for ws in sh.worksheets():
            if ws.title == "Sheet1" and len(sh.worksheets()) > 1:
                sh.del_worksheet(ws)
        print(f"Sheets: wrote {len(tabs)} tabs")
    else:
        print("Sheets: not configured; wrote CSVs to data/output")


if __name__ == "__main__":
    main()
