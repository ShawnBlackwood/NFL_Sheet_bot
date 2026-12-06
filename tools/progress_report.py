"""Builds the Bot Learning Progress data files from the five bots' memory branches.

accuracy.json: one row per bot, measure and day (NFL: week) with how many predictions were graded and the share right.
accounts.json: one row per simulated Picker account with its money since the bot started.
learned.json: one row per setting each bot has learned from its graded record (confidence scales, market weights, picker feedback).
Run from anywhere; reads git branches nfl/nba/nhl/cbb/soccer-model-memory of the NFL_Sheet_bot clone."""
import io, json, subprocess, sys, pathlib
from datetime import datetime, timezone
import pandas as pd

REPO = str(pathlib.Path(__file__).resolve().parents[1])
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
START = 10.0  # every simulated account was reset to $10 ...
RESET_AT = "2026-12-03 15:00"  # ... at this time (UTC); slips placed before it are left out of the accounts


FETCHED = set()


def raw(bot, name):
    if bot not in FETCHED:
        subprocess.run(["git", "-C", REPO, "fetch", "-q", "origin", f"{bot}-model-memory:refs/remotes/origin/{bot}-model-memory"], check=True)
        FETCHED.add(bot)
    r = subprocess.run(["git", "-C", REPO, "show", f"origin/{bot}-model-memory:{name}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def mem(bot, name):
    b = raw(bot, name)
    if b is None:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(b), compression="gzip" if name.endswith(".gz") else None, low_memory=False)


def js(bot, name):
    b = raw(bot, name)
    try:
        return json.loads(b) if b else None
    except ValueError:
        return None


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

# NHL: game goal totals against 5.5 (logged expected goals vs the final), once the game log carries them
if {"exp_home", "act_home"} <= set(g.columns):
    from scipy.stats import poisson
    t = g[g.exp_home.notna() & g.act_home.notna()].copy()
    lam = t.exp_home.astype(float) + t.exp_away.astype(float)
    t["right"] = ((1 - poisson.cdf(5, lam)) > 0.5) == ((t.act_home + t.act_away) > 5.5)
    add("NHL", "Total goals O/U 5.5 right", "day", t, "date", "date", "right")

# College: the side the bot favoured on the Polymarket spread and total lines it priced (graded from the final; pushes left out)
sd = mem("cbb", "market_sides.csv.gz")
if len(sd):
    sd = sd[sd.result.notna()].copy()
    sd["right"] = (sd.p_bot0 > 0.5) == (sd.result == 1)
    sd["date"] = sd.first_logged.str[:10]
    for (lg, kind), d in sd.groupby(["league", "kind"]):
        add(lg.upper(), f"Polymarket {kind}s right", "day", d, "date", "date", "right")

# Soccer: the model's spread (goal line) and team-total picks, by day
sc = mem("soccer", "pred_log.csv.gz")
if len(sc):
    sc["day"] = pd.to_datetime(sc.date, utc=True).dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")
    for col, measure in (("spread_hit", "Spread picks hit"), ("tt_hit", "Team-total picks hit")):
        d = sc[sc[col].notna()].copy()
        d["right"] = d[col].astype(str).isin(["True", "1.0", "1"])
        add("Soccer", measure, "day", d, "day", "day", "right")

# NFL: the side the bot leaned on Polymarket's game and prop markets, by kind and week (near-even prices only, one row per market)
mb = mem("nfl", "market_bets.csv.gz")
if len(mb):
    mb = mb[mb.result.isin([0, 1]) & mb.entry_prob.notna() & mb.entry_price.between(0.30, 0.70)].drop_duplicates("market_id")
    mb = mb.assign(right=(mb.entry_prob > 0.5) == (mb.result == 1))
    weeks = mem("nfl", "game_predictions.csv.gz")[["game_id", "week"]].drop_duplicates("game_id")
    mb = mb.merge(weeks.astype({"game_id": str}), left_on=mb.game_id.astype(str), right_on="game_id", how="inner", suffixes=("", "_w"))
    mb["date"] = mb.week.map(wk)
    mb["wlabel"] = "Week " + mb.week.astype(int).astype(str).str.zfill(2)
    for typ, d in mb.groupby("type"):
        add("NFL", f"Polymarket {typ.lower()} leans right", "week", d[d.date.notna()], "wlabel", "date", "right")

acc = pd.DataFrame(rows)
# 'date' of a week is the day its predictions were first logged; keep one per week
acc["date"] = acc.groupby(["series", "period"]).date.transform("min")

# Accounts: the Picker's simulated PrizePicks, Underdog and Polymarket accounts for each bot that has one
accts = []
for bot in ["nfl", "nba", "nhl"]:
    sl = mem(bot, "picker_slips.csv.gz")
    if len(sl):
        sl = sl[sl.placed_at.astype(object).where(sl.placed_at.notna(), "").astype(str) >= RESET_AT]
    for plat, st, pay in [("PrizePicks", "pp_stake", "pp_payout"), ("Underdog", "ud_stake", "ud_payout"), ("Polymarket", "pm_cost", "pm_payout")]:
        settled = sl[sl.status == "settled"]
        open_ = sl[sl.status == "placed"]
        staked, paid = float(settled[st].fillna(0).sum()), float(settled[pay].fillna(0).sum())
        open_stakes = float(open_[st].fillna(0).sum())
        accts.append({"bot": bot.upper(), "account": plat, "label": f"{bot.upper()} {plat}",
                      "slips_settled": int((settled[st].fillna(0) > 0).sum()), "staked": round(staked, 2), "paid_out": round(paid, 2),
                      "profit": round(paid - staked, 2), "open_stakes": round(open_stakes, 2),
                      "balance": round(START + paid - staked - open_stakes, 2),
                      "first_bet": str(sl.placed_at.dropna().min())[:10] if len(sl) and sl.placed_at.notna().any() else ""})
# College and soccer: one $10 Bet Account each (single bets, no slips), started at the same reset
for bot, label in [("cbb", "College"), ("soccer", "Soccer")]:
    ba = mem(bot, "bet_account.csv.gz")
    if not len(ba):
        accts.append({"bot": label, "account": "Bet Account", "label": f"{label} Bet Account", "slips_settled": 0, "staked": 0.0,
                      "paid_out": 0.0, "profit": 0.0, "open_stakes": 0.0, "balance": START, "first_bet": ""})
        continue
    done, open_ = ba[ba.status == "settled"], ba[ba.status == "open"]
    staked, paid = float(done.stake.sum()), float(done.payout.fillna(0).sum())
    accts.append({"bot": label, "account": "Bet Account", "label": f"{label} Bet Account", "slips_settled": len(done),
                  "staked": round(staked, 2), "paid_out": round(paid, 2), "profit": round(paid - staked, 2),
                  "open_stakes": round(float(open_.stake.sum()), 2), "balance": round(START + paid - staked - float(open_.stake.sum()), 2),
                  "first_bet": str(ba.placed_at.dropna().min())[:10]})
accts = pd.DataFrame(accts)

# What each bot has learned: every setting its graded record has moved, and how far
learned = []


def lrow(bot, source, kind, setting, value, graded=None, said=None, came=None, effect=""):
    learned.append({"bot": bot, "source": source, "kind": kind, "setting": setting,
                    "value": None if value is None else round(float(value), 3), "graded": None if graded is None else int(graded),
                    "said_pct": None if said is None else round(100 * float(said), 1),
                    "came_true_pct": None if came is None else round(100 * float(came), 1), "effect": effect})


def cal_rows(bot, name="calibration.json"):
    for kind, f in (js(bot, name) or {}).items():
        a = f.get("a", 1.0)
        eff = ("not enough graded yet" if f.get("a_hat") is None else "pulled toward 50% (was over-confident)" if a < 0.99
               else "pushed out (was under-confident)" if a > 1.01 else "no change")
        lrow(bot.upper() if bot != "soccer" else "Soccer", "graded predictions", kind, "confidence scale", a, f.get("n"),
             f.get("said"), f.get("came_true"), ("chances " + eff) if f.get("a_hat") is not None and eff != "no change" else eff)


def weight_rows(bot, files):
    for kind, name in files:
        f = js(bot, name)
        if f and "w" in f:
            lrow(bot.upper(), "graded prices", kind, "market weight", f["w"], f.get("n"),
                 effect="0 = trust the market price, 1 = trust the bot")


def feedback_rows(bot):
    fb = js(bot, "picker_feedback.json") or {}
    for key, v in sorted((fb.get("legs") or {}).items()):
        stat, side = key.split("|")
        lrow(bot.upper(), "graded prop leans", f"{stat} {side.lower()}", "chance adjustment (pts)", 100 * v["adj"], v["n"],
             v["pred"], v["real"], "muted: kept out of slips" if v.get("muted") else
             ("nudged " + ("up" if v["adj"] > 0 else "down")) if abs(v["adj"]) >= 0.005 else "no change")
    for tier, v in sorted((fb.get("tiers") or {}).items()):
        lrow(bot.upper(), "settled slips", f"{tier} slips", "stake scale", v["scale"], v["n"], v["pred"], v["real"],
             f"stakes x{v['scale']:.2f}")


for bot in ("nba", "nhl", "cbb", "soccer"):
    cal_rows(bot)
weight_rows("nba", [("Polymarket props", "market_weight.json")])
weight_rows("nhl", [("Polymarket moneylines", "market_weight.json")])
weight_rows("cbb", [("Polymarket moneylines", "market_weight.json"), ("Polymarket spreads", "market_weight_spread.json"),
                    ("Polymarket totals", "market_weight_total.json")])
weight_rows("nfl", [("Polymarket, all kinds", "market_weight.json")] +
            [(f"Polymarket {t.lower()}s", f"market_weight_{t.lower().replace(' ', '_')}.json")
             for t in ("Moneyline", "Spread", "Total", "Team Total", "Player Prop")])
for bot in ("nba", "nhl", "nfl"):
    feedback_rows(bot)
dec = (js("nfl", "state.json") or {}).get("decisions", {})
for key, label in (("min_edge_game", "min edge, game markets"), ("min_edge_prop", "min edge, player props"),
                   ("pp_margin", "PrizePicks safety margin")):
    if key in dec:
        lrow("NFL", "graded bets and CLV", label, "threshold", dec[key], effect="learned from results and closing prices")
learned = pd.DataFrame(learned)


# Leaderboard: one grade per bot and category, and overall. A category's score is how far its right % clears what a pick
# needs (a fixed baseline per category), shrunk toward 0 on small samples (x graded / (graded + SHRINK)), so 50 lucky picks
# can't top 800 steady ones. Overall is the categories' scores averaged, weighted by graded picks. Money (the simulated $10
# accounts) is shown and graded but left out of Overall until enough slips settle.
BASE = {"Game winners": 60.0,   # a plain favourite pick wins about this often
        "Spreads": 52.4, "Totals": 52.4,  # the break-even at standard -110 juice
        "Player props": 54.2}  # the 6-pick PrizePicks / Underdog Flex break-even per leg
SHRINK = 150
GRADES = [(10, "A"), (7, "A-"), (5, "B+"), (3, "B"), (1.5, "B-"), (0, "C+"), (-3, "C"), (-7, "D")]
BOT_OF = {"CBB": "College", "WCBB": "College"}
CATEGORY = {"Game winners right": "Game winners", "Men's winners right": "Game winners", "Women's winners right": "Game winners",
            "Polymarket spreads right": "Spreads", "Polymarket spread leans right": "Spreads", "Spread picks hit": "Spreads",
            "Polymarket totals right": "Totals", "Polymarket total leans right": "Totals", "Polymarket team total leans right": "Totals",
            "Total goals O/U 5.5 right": "Totals", "Team-total picks hit": "Totals",
            "Polymarket player prop leans right": "Player props", "Suggested picks hit": "Player props"}


def grade(x):
    return next((g for t, g in GRADES if x >= t), "F")


lb = acc.assign(bot=acc.bot.replace(BOT_OF), category=acc.measure.map(CATEGORY))
lb = lb[lb.category.notna()].assign(hits=lambda d: d.graded * d.right_pct / 100)
lb = lb.groupby(["bot", "category"], as_index=False)[["graded", "hits"]].sum()
# Props on real lines: NBA and NHL leans on near-even Polymarket prices (0.30-0.70, like NFL's) and every graded app / book
# line; the prop_log ladder lines far from the real line are left out (they are easy and inflate the rate).
for bot in ("nba", "nhl", "nfl"):
    parts = []
    if bot == "nba":
        p = mem("nba", "prop_log.csv.gz")
        p = p[p.result.isin(["OVER", "UNDER"]) & p.over_price0.fillna(p.over_price).between(0.30, 0.70)]
        parts.append(((p.p_over0.fillna(p.p_over) > 0.5) == (p.result == "OVER")))
    b = mem(bot, "book_prop_log.csv.gz")
    if len(b):
        b = b[b.result.isin(["OVER", "UNDER"])]
        parts.append(((b.p_over.astype(float) > 0.5) == (b.result == "OVER")))
    r = pd.concat(parts) if parts else pd.Series(dtype=bool)
    if len(r):
        row = {"bot": bot.upper(), "category": "Player props", "graded": int(len(r)), "hits": float(r.sum())}
        hit = (lb.bot == row["bot"]) & (lb.category == "Player props")
        if hit.any():  # NFL: add the app lines to its Polymarket prop leans and suggested picks
            lb.loc[hit, ["graded", "hits"]] += [row["graded"], row["hits"]]
        else:
            lb = pd.concat([lb, pd.DataFrame([row])], ignore_index=True)
lb["right_pct"] = (100 * lb.hits / lb.graded).round(1)
lb["baseline"] = lb.category.map(BASE)
lb["score"] = ((lb.right_pct - lb.baseline) * lb.graded / (lb.graded + SHRINK)).round(1)
money = accts.assign(bot=accts.bot.replace(BOT_OF)).groupby("bot", as_index=False)[["staked", "profit", "slips_settled"]].sum()
money = money.assign(category="Money", graded=money.slips_settled, right_pct=None, baseline=None,
                     score=(100 * money.profit / money.staked.where(money.staked > 0)).round(1))
money.loc[money.staked <= 0, "score"] = None
overall = lb.groupby("bot").apply(lambda d: pd.Series({"graded": int(d.graded.sum()),
                                                        "score": round(float((d.score * d.graded).sum() / d.graded.sum()), 1)}),
                                  include_groups=False).reset_index().assign(category="Overall")
overall["rank"] = overall.score.rank(ascending=False, method="min").astype(int)
leader = pd.concat([overall, lb.drop(columns="hits"), money.drop(columns=["staked", "slips_settled"])], ignore_index=True)
# Money is graded on return per dollar staked (ROI %), not on the accuracy scale: +10% or better is an A.
leader["grade"] = [None if pd.isna(s) else (grade(s / 2) if c == "Money" else grade(s)) for s, c in zip(leader.score, leader.category)]
leader["note"] = ["small sample" if c not in ("Overall", "Money") and n < 100 else ("no slips settled yet" if c == "Money" and not n else "")
                  for c, n in zip(leader.category, leader.graded)]
leader["profit"] = leader.bot.map(money.set_index("bot").profit).where(leader.category == "Money")
leader = leader.sort_values(["category", "score"], ascending=[True, False])
leader["graded"] = leader.graded.astype(int)
leader = leader.astype(object).where(leader.notna(), None)

code = pathlib.Path(__file__).read_text()
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
meta = [{"label": "gen.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "the bots' memory branches (prop_log, game_log, pred_log, market_sides, market_bets, game_predictions, suggested_picks, picker_slips, calibration, market weights, picker_feedback, state)"},
        {"label": "Built", "value": now}]
(OUT / "accuracy.json").write_text(json.dumps({"rows": acc.to_dict("records"), "meta": meta}))
(OUT / "accounts.json").write_text(json.dumps({"rows": accts.to_dict("records"), "meta": meta}))
(OUT / "leaderboard.json").write_text(json.dumps({"rows": leader[["rank", "bot", "category", "grade", "score", "right_pct", "baseline", "graded", "profit", "note"]].to_dict("records"), "meta": meta}))
(OUT / "learned.json").write_text(json.dumps({"rows": learned.astype(object).where(learned.notna(), None).to_dict("records"), "meta": meta}))
print(acc.to_string())
print(accts.to_string())
print(learned.to_string())
print(leader.to_string())
