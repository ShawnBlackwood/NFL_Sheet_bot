"""One run of the baseball bot: refresh games, price the next few days (models fitted on everything finished), log those predictions
(the pre-game copy is kept), grade the finished ones, learn from the graded record and back-test, and write the Google Sheet (or CSVs
in data/output when no sheet is set up)."""
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import BACKTEST_START, HORIZON_DAYS, LEAGUES, MEMORY, OUTPUT, SPREADSHEET_ID
import collector
import model
from core import calibrate, gsheets
from core.tz import tip_label

LOG = MEMORY / "pred_log.csv.gz"
CAL = MEMORY / "calibration.json"
KINDS = {"ml": "Moneyline", "rl": "Run line", "total": "Total runs", "tt": "Team total"}
LOG_COLS = ["id", "league", "date", "home", "away", "home_sp", "away_sp", "lam_home", "lam_away", "home_win", "exp_total",
            "fair_total", "ml_pick", "ml_p", "rl_pick", "rl_p", "total_pick", "total_p", "tt_pick", "tt_p", "logged_at",
            "hs", "as_", "ml_hit", "rl_hit", "total_hit", "tt_hit"]


def american(p):
    if not 0 < p < 1:
        return ""
    return f"{-round(100 * p / (1 - p)):d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p):d}"


def pct(p):
    return round(100 * float(p), 1)


def pick_text(k, pk):
    if k == "ml":
        return pk[0]
    a, line, _ = pk
    if k == "rl":
        return f"{a} {line:+.1f}"
    return f"{a} {line:.1f}"


def predict(g, now, cal):
    res = model.finished(g)
    up = g[(g.state == "Preview")].copy()
    when = pd.to_datetime(up.date, utc=True)
    up = up[(when >= now - pd.Timedelta(hours=1)) & (when <= now + pd.Timedelta(days=HORIZON_DAYS))]
    out = []
    for x in model.predict_games(up, res, now):
        pk = x["picks"]
        hw = calibrate.apply(x["home_win"], cal, "ml")
        x["home_win"] = hw
        x["ml_pick"], x["ml_p"] = (x["home"], hw) if hw >= 0.5 else (x["away"], 1 - hw)
        for k in ("rl", "total", "tt"):
            x[f"{k}_pick"] = pick_text(k, pk[k])
            x[f"{k}_p"] = calibrate.apply(pk[k][2], cal, k)
        x["fair_total"] = pk["fair_total"]
        out.append(x)
    priced = {str(x["id"]) for x in out}
    left = up[~up.id.astype(str).isin(priced)]
    if len(left):  # leagues with too little recent history (under 60 games) are not priced
        print("Not priced (too little league history):", ", ".join(f"{model.lg_name(k)} {len(v)} games" for k, v in left.groupby("league")))
    return out


def league_tab(preds):
    rows = []
    for x in sorted(preds, key=lambda p: p["date"]):
        pk = x["picks"]
        rows.append({"Start (CT)": tip_label(x["date"]), "Away": x["away"], "Home": x["home"],
                     "Away SP": x["away_sp"] or "TBA", "Home SP": x["home_sp"] or "TBA",
                     "Home Win %": pct(x["home_win"]), "Home Fair": american(x["home_win"]), "Away Fair": american(1 - x["home_win"]),
                     "Exp Away Runs": round(x["exp_away"], 2), "Exp Home Runs": round(x["exp_home"], 2),
                     "Run Line Pick": x["rl_pick"], "RL %": pct(x["rl_p"]),
                     "Fair Total": x["fair_total"], "Over Fair-1 %": pct(x["total_over"][x["fair_total"] - 1]),
                     "Over Fair %": pct(x["total_over"][x["fair_total"]]), "Over Fair+1 %": pct(x["total_over"][x["fair_total"] + 1]),
                     "Total Pick": x["total_pick"], "Total %": pct(x["total_p"]),
                     "Fair Away TT": pk["fair_away_tt"], "Fair Home TT": pk["fair_home_tt"],
                     "Team Total Pick": x["tt_pick"], "TT %": pct(x["tt_p"]),
                     "Note": "a team is new to the model: treat with care" if x["new_team"] else ""})
    return pd.DataFrame(rows)


def best_bets_tab(preds, top=40):
    rows = []
    for x in preds:
        for k, label in KINDS.items():
            p = x[f"{k}_p"]
            if p < 0.55:
                continue
            rows.append({"Start (CT)": tip_label(x["date"]), "League": x["league"], "Game": f"{x['away']} @ {x['home']}",
                         "Market": label, "Pick": x[f"{k}_pick"], "Bot %": pct(p), "Fair Price": american(p),
                         "Bet If Price Better Than": american(max(p - 0.04, 0.01))})
    if not rows:
        return pd.DataFrame({"Note": ["No games priced in the next few days."]})
    return pd.DataFrame(rows).sort_values("Bot %", ascending=False).head(top).reset_index(drop=True)


def update_log(preds, g, now):
    log = pd.read_csv(LOG, dtype={"id": str}) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame([{**{k: x.get(k) for k in LOG_COLS}, "logged_at": stamp} for x in preds], columns=LOG_COLS)
    started = set(g[g.state != "Preview"].id.astype(str))
    keep = log[~log.id.isin(new.id) | log.id.isin(started)]
    log = pd.concat([keep, new[~new.id.isin(keep.id)]], ignore_index=True)
    fin = model.finished(g).set_index("id")
    for i, r in log[log.hs.isna()].iterrows():
        if r.id not in fin.index:
            continue
        gm = fin.loc[r.id]
        pk = {"ml": (r.ml_pick, r.ml_p)}
        for k in ("rl", "total", "tt"):
            a, line = str(r[f"{k}_pick"]).rsplit(" ", 1)
            pk[k] = (a, float(line), r[f"{k}_p"])
        gr = model.grade(pk, r.home, r.away, int(gm.hs), int(gm.as_))
        log.loc[i, ["hs", "as_"]] = [int(gm.hs), int(gm.as_)]
        for k, v in gr.items():
            log.loc[i, k] = v
    log.to_csv(LOG, index=False, compression="gzip")
    return log


def accuracy(d, sample):
    rows = []
    for k, label in KINDS.items():
        h = pd.to_numeric(d.get(f"{k}_hit"), errors="coerce")
        p = pd.to_numeric(d.get(f"{k}_p"), errors="coerce")
        ok = h.notna()
        if not ok.any():
            continue
        h, p = h[ok], p[ok]
        rows.append({"Sample": sample, "Market": label, "Graded": int(ok.sum()), "Right %": pct(h.mean()), "Bot Said %": pct(p.mean()),
                     "Strong Picks (65%+)": int((p >= 0.65).sum()),
                     "Strong Right %": pct(h[p >= 0.65].mean()) if (p >= 0.65).any() else np.nan})
    return rows


def backtest_tab(bt):
    if not len(bt):
        return pd.DataFrame({"Note": ["No back-test yet."]})
    rows = []
    for lg, d in [("All", bt)] + list(bt.groupby("league")):
        t = d.hs + d.as_
        rows.append({"League": lg, "Games": len(d), "Moneyline Right %": pct(d.ml_hit.mean()), "Run Line Right %": pct(d.rl_hit.mean()),
                     "Total Right %": pct(d.total_hit.mean()), "Team Total Right %": pct(d.tt_hit.mean()),
                     "Avg Total": round(float(t.mean()), 2), "Bot Avg Total": round(float(d.exp_total.mean()), 2),
                     "Total Miss (runs)": round(float((t - d.exp_total).abs().mean()), 2)})
    return pd.DataFrame(rows)


def learn(log, bt):
    graded = log[log.hs.notna()] if len(log) and "hs" in log else pd.DataFrame()
    if len(bt) and len(graded) and "id" in bt and "id" in graded:
        bt = bt[~bt.id.astype(str).isin(graded.id.astype(str))]  # a game graded live is counted once
    d = pd.concat([x for x in (bt, graded) if len(x)], ignore_index=True) if len(bt) or len(graded) else pd.DataFrame()
    col = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(dtype=float)  # noqa: E731
    return calibrate.learn(CAL, {k: (col(f"{k}_p"), col(f"{k}_hit")) for k in KINDS})


def results_tab(log):
    g = log[log.hs.notna()].sort_values("date", ascending=False).head(300)
    if not len(g):
        return pd.DataFrame({"Note": ["Nothing graded yet; finished games the bot priced show up here."]})
    hw = lambda v: "" if pd.isna(v) else ("HIT" if float(v) == 1 else "MISS")  # noqa: E731
    return pd.DataFrame({"Date (CT)": [tip_label(x) for x in g.date], "League": g.league, "Game": g.away + " @ " + g.home,
                         "Score": g.as_.astype(int).astype(str) + "-" + g.hs.astype(int).astype(str),
                         "ML Pick": g.ml_pick, "ML": g.ml_hit.map(hw), "RL Pick": g.rl_pick, "RL": g.rl_hit.map(hw),
                         "Total Pick": g.total_pick, "Total": g.total_hit.map(hw), "TT Pick": g.tt_pick, "TT": g.tt_hit.map(hw)})


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    g = collector.collect()
    bt = model.backtest(g, BACKTEST_START)
    cal = calibrate.load(CAL)
    preds = predict(g, now, cal)
    log = update_log(preds, g, now)
    cal = learn(log, bt)
    tabs = {"Overview": pd.DataFrame([
                ("Last run (CT)", tip_label(now.isoformat())),
                ("Games priced (next days)", len(preds)),
                ("Back-test moneyline", f"{pct(bt.ml_hit.mean())}% of {len(bt)} games since {BACKTEST_START}" if len(bt) else ""),
                ("How it works", "Team run model (attack, run prevention, home edge) per league with a starting-pitcher adjustment; "
                                 "runs follow a negative binomial; extra innings resolved. Fair prices have no book margin: bet only "
                                 "when the app's price beats the bot's chance by about 4 points."),
                ("Starters", "Winter leagues do not announce starters in the feed, so their games are priced on team strength only.")],
                columns=["Item", "Value"]),
            "Best Bets": best_bets_tab(preds)}
    for name in dict.fromkeys(LEAGUES.values()):
        df = league_tab([x for x in preds if x["league"] == name])
        tabs[name] = df if len(df) else pd.DataFrame({"Start (CT)": [f"No games in the next {HORIZON_DAYS} days"]})
    tabs["Results"] = results_tab(log)
    acc = accuracy(log[log.hs.notna()], "Live") + accuracy(bt, f"Back-test since {BACKTEST_START}")
    tabs["Prediction Accuracy"] = pd.DataFrame(acc) if acc else pd.DataFrame({"Note": ["Nothing graded yet."]})
    tabs["Learning"] = calibrate.tab(cal)
    tabs["Backtest"] = backtest_tab(bt)
    for n, df in tabs.items():
        df.to_csv(OUTPUT / f"{n.replace(' ', '_').replace('(', '').replace(')', '').lower()}.csv", index=False)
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
