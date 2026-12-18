"""One run of the combat-sports bot: refresh cards, rebuild ratings and the distance model from every finished fight, price the
fights of the next few weeks, log them (the pre-fight copy is kept), grade finished ones, learn, and write the Google Sheet (or CSVs)."""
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
KINDS = {"winner": "Winner", "distance": "Goes the distance", "rounds": "Total rounds"}
LOG_COLS = ["id", "league", "event", "date", "wc", "rounds_sched", "f1", "f2", "p1", "p_dist", "winner_pick", "winner_p",
            "distance_pick", "distance_p", "rounds_pick", "rounds_p", "logged_at", "result", "winner_hit", "distance_hit", "rounds_hit"]


def american(p):
    if not 0 < p < 1:
        return ""
    return f"{-round(100 * p / (1 - p)):d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p):d}"


def pct(p):
    return round(100 * float(p), 1)


def predict(f, st, clf, class_rate, surv, now, cal):
    f = model.prep(f)
    up = f[(f.state == "pre") & (f.date >= now - pd.Timedelta(hours=6)) & (f.date <= now + pd.Timedelta(days=HORIZON_DAYS))]
    out = []
    for r in up.sort_values(["date", "card_order"]).itertuples():
        p1 = calibrate.apply(st.p1(r.f1, r.f2), cal, "winner")
        feats = st.features(r.f1, r.f2, r.wc, r.rounds_sched, class_rate)
        pdist = calibrate.apply(float(clf.predict_proba([feats])[0, 1]), cal, "distance") if clf is not None else 0.5
        pr = model.price(p1, pdist, r.rounds_sched, surv)
        rl = max(((f"Over {L}", v) for L, v in pr["over"].items()), key=lambda x: abs(x[1] - 0.5))
        rl = rl if rl[1] >= 0.5 else (rl[0].replace("Over", "Under"), 1 - rl[1])
        rl = (rl[0], calibrate.apply(rl[1], cal, "rounds"))
        out.append({"id": r.id, "league": r.league, "event": r.event, "date": r.date.isoformat(), "wc": r.wc,
                    "rounds_sched": r.rounds_sched, "f1": r.f1, "f2": r.f2, "p1": p1, "p_dist": pdist, "card_order": r.card_order,
                    "winner_pick": r.f1 if p1 >= 0.5 else r.f2, "winner_p": max(p1, 1 - p1),
                    "distance_pick": "Yes" if pdist >= 0.5 else "No", "distance_p": max(pdist, 1 - pdist),
                    "rounds_pick": rl[0], "rounds_p": rl[1], "price": pr,
                    "elo1": st.r.get(r.f1, model.ELO_START), "elo2": st.r.get(r.f2, model.ELO_START),
                    "n1": st.n.get(r.f1, 0), "n2": st.n.get(r.f2, 0)})
    return out


def fights_tab(preds):
    rows = []
    for x in preds:
        pr = x["price"]
        rows.append({"Date (CT)": tip_label(x["date"]), "Event": x["event"], "Bout": "Main event" if x["card_order"] == 1 else x["card_order"],
                     "Weight Class": x["wc"], "Rounds": x["rounds_sched"], "Fighter 1": x["f1"], "Fighter 2": x["f2"],
                     "F1 Win %": pct(x["p1"]), "F1 Fair": american(x["p1"]), "F2 Fair": american(1 - x["p1"]),
                     "Goes Distance %": pct(x["p_dist"]), "Distance Fair": american(x["p_dist"]),
                     **{f"Over {L} Rds %": pct(v) for L, v in pr["over"].items()},
                     "F1 by Decision %": pct(pr["f1_dec"]), "F1 Inside Distance %": pct(pr["f1_finish"]),
                     "F2 by Decision %": pct(pr["f2_dec"]), "F2 Inside Distance %": pct(pr["f2_finish"]),
                     "F1 Elo": round(x["elo1"]), "F2 Elo": round(x["elo2"]), "F1 Fights": x["n1"], "F2 Fights": x["n2"],
                     "Note": "a fighter has under 3 rated fights: treat with care" if min(x["n1"], x["n2"]) < 3 else ""})
    if not rows:
        return pd.DataFrame({"Date (CT)": [f"No UFC or PFL fights listed in the next {HORIZON_DAYS} days"]})
    return pd.DataFrame(rows)


def best_bets_tab(preds, top=40):
    rows = []
    for x in preds:
        for k, label in KINDS.items():
            p = x[f"{k}_p"]
            if p < 0.55:
                continue
            rows.append({"Date (CT)": tip_label(x["date"]), "Fight": f"{x['f1']} vs {x['f2']}", "Event": x["event"], "Market": label,
                         "Pick": x[f"{k}_pick"], "Bot %": pct(p), "Fair Price": american(p),
                         "Bet If Price Better Than": american(max(p - 0.04, 0.01)),
                         "Note": "few rated fights" if min(x["n1"], x["n2"]) < 3 else ""})
    if not rows:
        return pd.DataFrame({"Note": ["No fights priced yet."]})
    return pd.DataFrame(rows).sort_values("Bot %", ascending=False).head(top).reset_index(drop=True)


def update_log(preds, f, now):
    log = pd.read_csv(LOG, dtype={"id": str}) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame([{**{k: x.get(k) for k in LOG_COLS}, "logged_at": stamp} for x in preds], columns=LOG_COLS)
    started = set(f[f.state != "pre"].id.astype(str))
    keep = log[~log.id.isin(new.id) | log.id.isin(started)]
    log = pd.concat([keep, new[~new.id.isin(keep.id)]], ignore_index=True)
    done = model.prep(f).set_index("id")
    for i, r in log[log.result.isna()].iterrows():
        if r.id not in done.index:
            continue
        g = done.loc[r.id]
        if g.status == "STATUS_CANCELED":
            log.loc[i, "result"] = "cancelled"
            continue
        if g.status != "STATUS_FINAL" or np.isnan(g.distance):
            continue
        if g.winner not in (1, 2):
            log.loc[i, "result"] = "draw / no contest"
            continue
        won = r.f1 if g.winner == 1 else r.f2
        log.loc[i, "result"] = f"{won} ({'decision' if g.distance else f'finish R{int(g.end_round)}'})"
        log.loc[i, "winner_hit"] = int(won == r.winner_pick)
        log.loc[i, "distance_hit"] = int((g.distance == 1) == (r.distance_pick == "Yes"))
        side, line = str(r.rounds_pick).split(" ")
        log.loc[i, "rounds_hit"] = int((g.length > float(line)) == (side == "Over"))
    log.to_csv(LOG, index=False, compression="gzip")
    return log


def bt_picks(bt):
    """Back-test rows in the log's pick format, for accuracy and learning."""
    b = bt.copy()
    b["winner_p"] = np.maximum(b.p1, 1 - b.p1)
    b["winner_hit"] = np.where(b.p1 >= 0.5, b.y, 1 - b.y)
    b["distance_p"] = np.maximum(b.p_dist, 1 - b.p_dist)
    b["distance_hit"] = np.where(b.p_dist >= 0.5, b.distance, 1 - b.distance)
    ov = b["over_1.5"].where(b.rounds_sched <= 3, b.get("over_2.5"))
    line = np.where(b.rounds_sched <= 3, 1.5, 2.5)
    act = (b.length > line).astype(float)
    b["rounds_p"] = np.maximum(ov, 1 - ov)
    b["rounds_hit"] = np.where(ov >= 0.5, act, 1 - act)
    return b


def accuracy(d, sample):
    rows = []
    for k, label in KINDS.items():
        h, p = pd.to_numeric(d.get(f"{k}_hit"), errors="coerce"), pd.to_numeric(d.get(f"{k}_p"), errors="coerce")
        ok = h.notna()
        if not ok.any():
            continue
        h, p = h[ok], p[ok]
        rows.append({"Sample": sample, "Market": label, "Graded": int(ok.sum()), "Right %": pct(h.mean()), "Bot Said %": pct(p.mean()),
                     "Strong Picks (65%+)": int((p >= 0.65).sum()),
                     "Strong Right %": pct(h[p >= 0.65].mean()) if (p >= 0.65).any() else np.nan})
    return rows


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    f = collector.collect()
    st, clf, class_rate, surv, bt = model.walk(f, BACKTEST_START)
    bt = bt_picks(bt)
    cal = calibrate.load(CAL)
    preds = predict(f, st, clf, class_rate, surv, now, cal)
    log = update_log(preds, f, now)
    g = log[log.winner_hit.notna()]
    d = pd.concat([bt] + ([g] if len(g) else []), ignore_index=True)
    cal = calibrate.learn(CAL, {k: (pd.to_numeric(d[f"{k}_p"], errors="coerce"), pd.to_numeric(d[f"{k}_hit"], errors="coerce"))
                                for k in KINDS})
    ratings = pd.DataFrame([(p, round(r), st.n.get(p, 0)) for p, r in st.r.items() if st.n.get(p, 0) >= 3],
                           columns=["Fighter", "Elo", "Fights"]).sort_values("Elo", ascending=False).head(300)
    res = log[log.result.notna()].sort_values("date", ascending=False).head(300)
    hw = lambda v: "" if pd.isna(v) else ("HIT" if float(v) == 1 else "MISS")  # noqa: E731
    tabs = {"Overview": pd.DataFrame([
                ("Last run (CT)", tip_label(now.isoformat())),
                ("Fights stored", f"{len(f)} UFC and PFL fights since 2016"),
                ("Fights priced", len(preds)),
                ("Back-test winner", f"{pct(bt.winner_hit.mean())}% of {len(bt)} fights since {BACKTEST_START}" if len(bt) else ""),
                ("How it works", "Fighter Elo for the winner; a logistic model (weight class, both fighters' finish rates, Elo gap, "
                                 "five-rounder) for going the distance; finish-time spread for round totals. Method splits treat "
                                 "winner and method as independent. ESPN does not say KO or submission, so those are not priced.")],
                columns=["Item", "Value"]),
            "Best Bets": best_bets_tab(preds), "Upcoming Fights": fights_tab(preds),
            "Results": pd.DataFrame({"Date (CT)": [tip_label(x) for x in res.date], "Fight": res.f1 + " vs " + res.f2,
                                     "Result": res.result, "Winner Pick": res.winner_pick, "Winner": res.winner_hit.map(hw),
                                     "Distance Pick": res.distance_pick, "Distance": res.distance_hit.map(hw),
                                     "Rounds Pick": res.rounds_pick, "Rounds": res.rounds_hit.map(hw)}) if len(res)
            else pd.DataFrame({"Note": ["Nothing graded yet."]}),
            "Prediction Accuracy": pd.DataFrame(accuracy(g, "Live") + accuracy(bt, f"Back-test since {BACKTEST_START}")),
            "Learning": calibrate.tab(cal), "Ratings": ratings.reset_index(drop=True)}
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
