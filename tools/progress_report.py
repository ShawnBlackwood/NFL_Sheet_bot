"""Builds the Bot Learning Progress data files from the four bots' memory branches.

accuracy.json: one row per bot, measure and day (NFL: week) with how many predictions were graded and the share right.
accounts.json: one row per simulated Picker account with its money since the bot started.
Run from anywhere; reads git branches nfl/nba/nhl/cbb-model-memory of the NFL_Sheet_bot clone."""
import io, json, subprocess, sys, pathlib
from datetime import datetime, timezone
import pandas as pd

REPO = str(pathlib.Path(__file__).resolve().parents[1])
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
START = 100.0  # every simulated account starts with $100


def mem(bot, name):
    subprocess.run(["git", "-C", REPO, "fetch", "-q", "origin", f"{bot}-model-memory:refs/remotes/origin/{bot}-model-memory"], check=True)
    raw = subprocess.run(["git", "-C", REPO, "show", f"origin/{bot}-model-memory:{name}"], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(raw), compression="gzip" if name.endswith(".gz") else None)


rows = []


def add(bot, measure, unit, key_df, label_col, date_col, right_col, phase=None):
    for k, d in key_df.groupby(label_col, sort=True):
        rows.append({"bot": bot, "measure": measure, "series": f"{bot} · {measure}", "unit": unit, "period": str(k),
                     "date": str(d[date_col].iloc[0])[:10], "graded": int(len(d)),
                     "right_pct": round(100 * float(d[right_col].mean()), 1),
                     "phase": (phase(d) if phase else "live")})


# NBA: every prop line, the bot's pre-game lean against the result
n = mem("nba", "prop_log.csv.gz")
n = n[n.result.isin(["OVER", "UNDER"])].copy()
n["right"] = (n.p_over0.fillna(n.p_over) > 0.5) == (n.result == "OVER")
add("NBA", "Prop leans right", "day", n, "date", "date", "right")

# NHL: player props and game winners
h = mem("nhl", "prop_log.csv.gz")
h = h[h.result.isin(["OVER", "UNDER"])].copy()
h["right"] = (h.p_over > 0.5) == (h.result == "OVER")
add("NHL", "Prop leans right", "day", h, "date", "date", "right")
g = mem("nhl", "game_log.csv.gz")
g = g[g.result_home_win.notna()].copy()
g["right"] = (g.p_home0.fillna(g.p_home) > 0.5) == (g.result_home_win == 1)
add("NHL", "Game winners right", "day", g, "date", "date", "right")

# College: full-game winners, men's and women's
c = mem("cbb", "pred_log.csv.gz")
c = c[(c.segment == "Full Game") & c.act_margin.notna() & (c.act_margin != 0)].copy()
c["right"] = (c.p_home0 > 0.5) == (c.act_margin > 0)
add("CBB", "Men's winners right", "day", c[c.league == "cbb"], "date", "date", "right")
add("WCBB", "Women's winners right", "day", c[c.league == "wcbb"], "date", "date", "right")

# NFL: game winners by week (weeks before the bot went live were back-filled from the model), and the suggested pick'em plays
f = mem("nfl", "game_predictions.csv.gz")
f = f[f.actual_margin.notna() & (f.actual_margin != 0)].copy()
f["right"] = (f.home_win_prob > 0.5) == (f.actual_margin > 0)
wk = mem("nfl", "prop_predictions.csv.gz").groupby("week").first_logged.min().str[:10]
f["date"] = f.week.map(wk)
f["wlabel"] = "Week " + f.week.astype(str).str.zfill(2)
add("NFL", "Game winners right", "week", f, "wlabel", "date", "right",
    phase=lambda d: "back-filled" if (d.source == "backfill").all() else "live")
s = mem("nfl", "suggested_picks.csv.gz")
s = s[s.result.isin(["HIT", "MISS"])].copy()
s["right"] = s.result == "HIT"
s["wlabel"] = "Week " + s.week.astype(str).str.zfill(2)
s["date"] = s.kickoff.str[:10]
add("NFL", "Suggested picks hit", "week", s, "wlabel", "date", "right")

acc = pd.DataFrame(rows)
# 'date' of a week is the day its predictions were first logged; keep one per week
acc["date"] = acc.groupby(["series", "period"]).date.transform("min")

# Accounts: the Picker's simulated PrizePicks, Underdog and Polymarket accounts for each bot that has one
accts = []
for bot in ["nfl", "nba", "nhl"]:
    sl = mem(bot, "picker_slips.csv.gz")
    for plat, st, pay in [("PrizePicks", "pp_stake", "pp_payout"), ("Underdog", "ud_stake", "ud_payout"), ("Polymarket", "pm_cost", "pm_payout")]:
        settled = sl[sl.status == "settled"]
        open_ = sl[sl.status == "placed"]
        staked, paid = float(settled[st].fillna(0).sum()), float(settled[pay].fillna(0).sum())
        open_stakes = float(open_[st].fillna(0).sum())
        accts.append({"bot": bot.upper(), "account": plat, "label": f"{bot.upper()} {plat}",
                      "slips_settled": int((settled[st].fillna(0) > 0).sum()), "staked": round(staked, 2), "paid_out": round(paid, 2),
                      "profit": round(paid - staked, 2), "open_stakes": round(open_stakes, 2),
                      "balance": round(START + paid - staked - open_stakes, 2),
                      "first_bet": str(sl.placed_at.dropna().min())[:10] if sl.placed_at.notna().any() else ""})
accts = pd.DataFrame(accts)

code = pathlib.Path(__file__).read_text()
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
meta = [{"label": "gen.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "the bots' memory branches (prop_log, game_log, pred_log, game_predictions, suggested_picks, picker_slips)"},
        {"label": "Built", "value": now}]
(OUT / "accuracy.json").write_text(json.dumps({"rows": acc.to_dict("records"), "meta": meta}))
(OUT / "accounts.json").write_text(json.dumps({"rows": accts.to_dict("records"), "meta": meta}))
print(acc.to_string())
print(accts.to_string())
