"""One run of the golf bot: refresh rounds and fields, rate every player, simulate the next event(s), log the board before round 1
(that copy is kept), grade logged boards once the event is final, back-test, and write the Google Sheet (or CSVs)."""
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import BACKTEST_START, HORIZON_DAYS, MEMORY, OUTPUT, SPREADSHEET_ID, TOURS
import collector
import model
from core import gsheets
from core.tz import tip_label

LOG = MEMORY / "pred_log.csv.gz"
MARKETS = {"win": ("Win", 1), "top5": ("Top 5", 5), "top10": ("Top 10", 10), "top20": ("Top 20", 20)}


def american(p):
    if not 0 < p < 1:
        return ""
    return f"{-round(100 * p / (1 - p)):d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p):d}"


def pct(p):
    return round(100 * float(p), 1)


def upcoming(events, now):
    e = events[(events.state == "pre") & events.field.notna()]
    st = pd.to_datetime(e.start, utc=True)
    return e[(st <= now + pd.Timedelta(days=HORIZON_DAYS)) & (e.players >= 20)]


def board_tab(b, ev):
    rows = []
    for r in b.itertuples():
        rows.append({"Event": ev.event, "Tour": TOURS.get(ev.tour, ev.tour), "Rank": len(rows) + 1, "Player": r.player,
                     "Skill (strokes vs field)": round(r.skill, 2), "Rounds Rated": r.rounds,
                     "Win %": pct(r.win), "Win Fair": american(r.win), "Top 5 %": pct(r.top5), "Top 5 Fair": american(r.top5),
                     "Top 10 %": pct(r.top10), "Top 10 Fair": american(r.top10), "Top 20 %": pct(r.top20),
                     "Top 20 Fair": american(r.top20), "Make Cut %": pct(r.make_cut), "Make Cut Fair": american(r.make_cut),
                     "Note": "few rated rounds: treat with care" if r.rounds < 12 else ""})
    return pd.DataFrame(rows)


def matchup_tab(field, b, totals, ev):
    rows = []
    for m in model.h2h(field, totals, model.matchup_pairs(b)):
        p = m["a_win"] / (1 - m["push"]) if m["push"] < 1 else 0.5
        rows.append({"Event": ev.event, "Player A": m["a"], "Player B": m["b"], "A Wins % (no push)": pct(p),
                     "A Fair": american(p), "B Fair": american(1 - p), "Push %": pct(m["push"])})
    return pd.DataFrame(rows)


def update_log(boards, rounds, events, now):
    log = pd.read_csv(LOG, dtype={"event_id": str}) if LOG.exists() else pd.DataFrame()
    stamp = now.strftime("%Y-%m-%d %H:%M")
    for ev_id, b in boards.items():
        started = (rounds.event_id.astype(str) == ev_id).any()
        if started:
            continue  # keep the pre-round-1 board
        if len(log) and "event_id" in log:
            log = log[log.event_id != ev_id]
        log = pd.concat([log, b.assign(event_id=ev_id, logged_at=stamp)], ignore_index=True)
    if len(log):
        log["place"] = log.get("place", pd.Series(np.nan, index=log.index))
        fin = events[events.state == "post"].event_id.astype(str)
        for ev_id in set(log.event_id) & set(fin):
            r = rounds[rounds.event_id.astype(str) == ev_id]
            act = r.groupby("player").agg(strokes=("strokes", "sum"), n=("round", "nunique"))
            if not len(act):
                continue  # no rounds on file yet: grade on a later run
            rounds_played = int(act.n.max())
            place = act[act.n == rounds_played].strokes.rank(method="min")   # a mid-event withdrawal gets no place
            i = log.event_id == ev_id
            log.loc[i, "place"] = log.loc[i, "player"].map(place)
            log.loc[i, "made"] = log.loc[i, "player"].isin(act.index[act.n >= 3]).astype(int)
        log.to_csv(LOG, index=False, compression="gzip")
    return log


def accuracy(b, sample):
    if not len(b) or "place" not in b:
        return []
    b = b[b.made.notna()] if "made" in b else b   # missed cuts (no place) stay in: they count as not finishing top N
    rows = []
    for k, (label, lim) in MARKETS.items():
        y = (b.place <= lim).astype(float)
        p = b[k].astype(float)
        strong = p >= (0.4 if lim >= 10 else 0.2 if lim == 5 else 0.1)
        rows.append({"Sample": sample, "Market": label, "Player-events": len(b), "Bot Said %": pct(p.mean()), "Happened %": pct(y.mean()),
                     "Brier": round(float(((p - y) ** 2).mean()), 4), "Flat Brier": round(float(((y.mean() - y) ** 2).mean()), 4),
                     "Strong Calls": int(strong.sum()), "Strong Said %": pct(p[strong].mean()) if strong.any() else np.nan,
                     "Strong Happened %": pct(y[strong].mean()) if strong.any() else np.nan})
    y = b.made.astype(float)
    rows.append({"Sample": sample, "Market": "Make cut", "Player-events": len(b), "Bot Said %": pct(b.make_cut.mean()),
                 "Happened %": pct(y.mean()), "Brier": round(float(((b.make_cut - y) ** 2).mean()), 4),
                 "Flat Brier": round(float(((y.mean() - y) ** 2).mean()), 4)})
    return rows


def main():
    warnings.filterwarnings("ignore")
    now = pd.Timestamp(datetime.now(timezone.utc))
    rounds, events = collector.collect()
    sk = model.skills(rounds, now)
    tabs, boards, mtabs = {}, {}, []
    up = upcoming(events, now)
    for ev in up.itertuples():
        field = [p for p in str(ev.field).split("|") if p]
        b, totals = model.simulate(field, sk)
        boards[str(ev.event_id)] = b
        name = f"{TOURS.get(ev.tour, ev.tour)} Board"
        n = 2
        while name in tabs:  # a second event of the same tour in the window gets its own tab
            name = f"{TOURS.get(ev.tour, ev.tour)} Board {n}"
            n += 1
        tabs[name] = board_tab(b, ev)
        mtabs.append(matchup_tab(field, b, totals, ev))
    for t in TOURS.values():
        tabs.setdefault(f"{t} Board", pd.DataFrame({"Event": [f"No {t} stroke-play event with a field posted in the next "
                                                              f"{HORIZON_DAYS} days"]}))
    tabs["Matchups"] = pd.concat(mtabs, ignore_index=True) if mtabs else pd.DataFrame({"Note": ["No upcoming field yet."]})
    log = update_log(boards, rounds, events, now)
    bt, bm = model.backtest(rounds, events, BACKTEST_START, sims=3000)
    acc = accuracy(log[log.made.notna()] if len(log) and "made" in log else pd.DataFrame(), "Live") + \
        accuracy(bt, f"Back-test since {BACKTEST_START}")
    if len(bm):
        bm["right"] = np.where(bm.p_a >= 0.5, bm.a_won, 1 - bm.a_won)
        acc.append({"Sample": f"Back-test since {BACKTEST_START}", "Market": "72-hole matchups (close pairs)",
                    "Player-events": len(bm), "Bot Said %": pct(np.maximum(bm.p_a, 1 - bm.p_a).mean()),
                    "Happened %": pct(bm.right.mean())})
    rated = pd.DataFrame([(p, s, n) for p, (s, n) in sk.items() if n >= 12], columns=["Player", "Skill (strokes vs field)", "Rounds"])
    tabs = {"Overview": pd.DataFrame([
                ("Last run (CT)", tip_label(now.isoformat())),
                ("Rounds stored", f"{len(rounds)} player-rounds from {events.event_id.nunique()} events since 2024"),
                ("Upcoming events priced", ", ".join(up.event) if len(up) else "none (off-season or field not posted yet)"),
                ("How it works", "Skill = strokes per round against the field, adjusted for how hard each round played (recent rounds "
                                 "count more). Each event is simulated 20,000 times with the cut. Fair prices have no book margin: "
                                 "outright and top-N markets carry big margins, so bet only when the app's price is clearly longer.")],
                columns=["Item", "Value"]), **tabs,
            "Prediction Accuracy": pd.DataFrame(acc) if acc else pd.DataFrame({"Note": ["Nothing graded yet."]}),
            "Ratings": rated.sort_values("Skill (strokes vs field)").head(250).round(2).reset_index(drop=True)}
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
