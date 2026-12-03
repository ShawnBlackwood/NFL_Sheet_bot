"""Audit of every sheet: how accurate each bot really is, simulated betting and slip results, and data checks.

Reads the graded logs on the bots' memory branches (nba/nhl/cbb/nfl/soccer-model-memory) and writes audit.json (one section per
sheet) plus a printed summary. Run: python3 tools/audit.py <out dir>

Sections, where the sheet has the data:
  calibration   the bot's leaned side bucketed by its chance: said vs came true, the expected calibration error (ECE) and the
                fitted confidence scale (core.calibrate: under 1 = over-confident)
  vs_market     Brier score of the bot and of the market midpoint on the same graded rows, split by how wide the book was
  bets          flat $1 bets on every side where the bot's chance beat the buy price by an edge threshold, with a bootstrap
                90% interval on the return per dollar, and the shared bet rule (core.market.bet_ok)
  slips         settled Picker slips: the chance the bot gave each slip against how many came in, and a Monte Carlo of the
                same slips with each leg's chance replaced by what legs at that chance really hit
  integrity     games past their date that were never graded, rows logged after the start, duplicate rows
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from core import calibrate  # noqa: E402
from core.market import bet_ok  # noqa: E402
from core.slips import PP_FLEX, PP_POWER  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RNG = np.random.default_rng(7)
TODAY = pd.Timestamp.now(tz="UTC").normalize()
_fetched = set()


def mem(bot, name):
    if bot not in _fetched:
        subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin", f"{bot}-model-memory:refs/remotes/origin/{bot}-model-memory"])
        _fetched.add(bot)
    r = subprocess.run(["git", "-C", str(REPO), "show", f"origin/{bot}-model-memory:{name}"], capture_output=True)
    if r.returncode:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(r.stdout), compression="gzip" if name.endswith(".gz") else None, low_memory=False)


# ------------------------------------------------------------------ measures
def calib(p, y, label):
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)}).dropna()
    if len(d) < 20:
        return {"label": label, "n": len(d)}
    side = np.maximum(d.p, 1 - d.p)
    right = np.where(d.p >= 0.5, d.y, 1 - d.y)
    bins = pd.cut(side, [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
    t = pd.DataFrame({"bin": bins, "said": side, "right": right}).groupby("bin", observed=True).agg(
        n=("right", "size"), said=("said", "mean"), came=("right", "mean")).reset_index()
    ece = float((t.n * (t.said - t.came).abs()).sum() / t.n.sum())
    f = calibrate.fit(d.p, d.y)
    return {"label": label, "n": len(d), "said": round(100 * float(side.mean()), 1), "came": round(100 * float(right.mean()), 1),
            "ece_pts": round(100 * ece, 2), "scale": f.get("a_hat"), "brier": round(float(((d.p - d.y) ** 2).mean()), 4),
            "bins": [{"bin": str(r.bin), "n": int(r.n), "said": round(100 * r.said, 1), "came": round(100 * r.came, 1)} for r in t.itertuples()]}


def vs_market(p, mk, y, spread=None, label=""):
    d = pd.DataFrame({"p": p, "mk": mk, "y": y, "s": spread if spread is not None else np.nan}).astype(float).dropna(subset=["p", "mk", "y"])
    if len(d) < 20:
        return {"label": label, "n": len(d)}
    out = {"label": label, "n": len(d), "brier_bot": round(float(((d.p - d.y) ** 2).mean()), 4),
           "brier_market": round(float(((d.mk - d.y) ** 2).mean()), 4)}
    if d.s.notna().any():
        out["by_spread"] = []
        for lo, hi, name in ((0, 0.10, "tight (under 10¢)"), (0.10, 0.30, "10–30¢"), (0.30, 9, "wide (30¢+)")):
            q = d[(d.s >= lo) & (d.s < hi)]
            if len(q) >= 20:
                out["by_spread"].append({"book": name, "n": len(q), "brier_bot": round(float(((q.p - q.y) ** 2).mean()), 4),
                                         "brier_market": round(float(((q.mk - q.y) ** 2).mean()), 4)})
    return out


def boot(profit, n=2000):
    profit = np.asarray(profit, float)
    if len(profit) < 5:
        return None, None
    m = profit[RNG.integers(0, len(profit), (n, len(profit)))].mean(1)
    return round(float(np.percentile(m, 5)), 3), round(float(np.percentile(m, 95)), 3)


def bet_sim(sides, label, rule=True):
    """sides: DataFrame of p (bot chance of the side), price (cost to buy it, 0-1), win (1/0), spread (book width, optional)."""
    d = sides.dropna(subset=["p", "price", "win"])
    d = d[d.price.between(0.03, 0.97)]
    out = {"label": label, "sides": len(d), "thresholds": []}
    for th in (0.02, 0.05, 0.08, 0.12):
        q = d[d.p - d.price >= th]
        if len(q):
            prof = q.win / q.price - 1
            lo, hi = boot(prof)
            out["thresholds"].append({"edge_at_least": th, "bets": len(q), "won_pct": round(100 * float(q.win.mean()), 1),
                                      "avg_price": round(float(q.price.mean()), 3), "roi": round(float(prof.mean()), 3), "roi_90": [lo, hi]})
    if rule:
        sp = d.spread if "spread" in d else None
        ok = np.asarray(bet_ok(d.p, d.price, sp), bool)
        q = d[ok]
        if len(q):
            prof = q.win / q.price - 1
            lo, hi = boot(prof)
            out["bet_rule"] = {"bets": len(q), "won_pct": round(100 * float(q.win.mean()), 1), "roi": round(float(prof.mean()), 3), "roi_90": [lo, hi],
                               **bankroll(q)}
    return out


def bankroll(q, n_bets=100, runs=4000):
    """Monte Carlo of the next n_bets bets like these (resampled from the graded ones), 2% of a $100 bankroll on each:
    the chance of ending up, and the median and 10th percentile bankroll."""
    q = q.reset_index(drop=True)
    if len(q) < 20:
        return {}
    idx = RNG.integers(0, len(q), (runs, n_bets))
    price, win = q.price.values[idx], q.win.values[idx]
    bank = np.full(runs, 100.0)
    for j in range(n_bets):
        stake = 0.02 * bank
        bank = bank - stake + np.where(win[:, j] == 1, stake / price[:, j], 0)
    return {"sim_100_bets": {"p_up_pct": round(100 * float((bank > 100).mean()), 1), "median": round(float(np.median(bank)), 1),
                             "p10": round(float(np.percentile(bank, 10)), 1)}}


def slip_sim(slips, leg_table, label):
    """Settled slips: predicted vs real, and a Monte Carlo with each leg's chance replaced by the real hit rate at that chance."""
    s = slips[slips.status.eq("settled") & slips.leg_results.notna()] if len(slips) else slips
    if not len(s):
        return {"label": label, "settled": 0}
    rows, sims = [], []
    for r in s.itertuples():
        try:
            legs = json.loads(r.legs)
        except (TypeError, ValueError):
            continue
        res = [x.strip() for x in str(r.leg_results).split(",")]
        if any(x not in ("HIT", "MISS") for x in res):
            continue
        ps = np.array([float(L.get("p", np.nan)) for L in legs])
        real = np.array([leg_table(p) for p in ps])
        hits = sum(x == "HIT" for x in res)
        n = len(legs)
        pay = PP_POWER.get(n, 0) if r.mode == "Power" else PP_FLEX.get(n, {})
        payout = (lambda k: pay if k == n else 0.0) if r.mode == "Power" else (lambda k: pay.get(k, 0.0))
        # Monte Carlo of the same slip, legs independent, at the bot's chances and at the real hit rates
        draws_bot = (RNG.random((4000, n)) < ps).sum(1)
        draws_real = (RNG.random((4000, n)) < real).sum(1)
        ev_bot = float(np.mean([payout(k) for k in draws_bot])) - 1
        ev_real = float(np.mean([payout(k) for k in draws_real])) - 1
        same_game = len({L.get("game_id") for L in legs}) < n
        rows.append({"mode": r.mode, "n": n, "risk": r.risk, "p_all_bot": float(np.prod(ps)), "p_all_real": float(np.prod(real)),
                     "all_hit": hits == n, "realised": payout(hits) - 1, "ev_bot": ev_bot, "ev_real": ev_real, "same_game": same_game})
        sims.append(payout(hits) - 1)
    d = pd.DataFrame(rows)
    if d.empty:
        return {"label": label, "settled": 0}
    lo, hi = boot(d.realised)
    by = d.groupby(["mode", "n"]).agg(slips=("realised", "size"), all_hit_pct=("all_hit", "mean"), bot_said_pct=("p_all_bot", "mean"),
                                       real_rate_pct=("p_all_real", "mean"), ev_bot=("ev_bot", "mean"), ev_real=("ev_real", "mean"),
                                       realised=("realised", "mean")).reset_index()
    for c in ("all_hit_pct", "bot_said_pct", "real_rate_pct"):
        by[c] = (100 * by[c]).round(1)
    for c in ("ev_bot", "ev_real", "realised"):
        by[c] = by[c].round(3)
    return {"label": label, "settled": len(d), "realised_per_$1": round(float(d.realised.mean()), 3), "realised_90": [lo, hi],
            "ev_bot_per_$1": round(float(d.ev_bot.mean()), 3), "ev_at_real_rates_per_$1": round(float(d.ev_real.mean()), 3),
            "same_game_slips_pct": round(100 * float(d.same_game.mean()), 1), "by_type": by.to_dict("records")}


def leg_rates(p, y):
    """A function chance -> the real hit rate of leaned sides near that chance (5-point buckets, shrunk to the chance itself)."""
    side = np.maximum(p, 1 - p)
    right = np.where(p >= 0.5, y, 1 - y)
    d = pd.DataFrame({"s": side, "r": right}).dropna()
    d["b"] = (d.s * 20).astype(int)
    t = d.groupby("b").agg(n=("r", "size"), r=("r", "mean"), s=("s", "mean"))

    def f(x):
        b = int(x * 20)
        if b not in t.index:
            return x
        row = t.loc[b]
        w = row.n / (row.n + 50)
        return float(w * (row.r + (x - row.s)) + (1 - w) * x)
    return f


def integrity(df, date_col, graded_col, label, tip_col=None, first_col="first_logged", keys=None):
    out = {"label": label, "rows": len(df)}
    if not len(df):
        return out
    dt = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    old = df[dt < TODAY - pd.Timedelta(days=2)]
    out["past_rows"] = len(old)
    out["ungraded_past_pct"] = round(100 * float(old[graded_col].isna().mean()), 2) if len(old) else 0.0
    if tip_col and tip_col in df and first_col in df:
        tip = pd.to_datetime(df[tip_col], utc=True, errors="coerce")
        first = pd.to_datetime(df[first_col], utc=True, errors="coerce")
        out["logged_after_start_pct"] = round(100 * float(((first > tip) & tip.notna()).mean()), 2)
    if keys:
        out["duplicate_rows"] = int(df.duplicated(keys).sum())
    return out


# ------------------------------------------------------------------ sheets
audit = {}


def nba():
    a = {}
    log = mem("nba", "prop_log.csv.gz")
    g = log[log.result.isin(["OVER", "UNDER"])].copy()
    g["p"], g["y"] = g.p_over0.fillna(g.p_over), (g.result == "OVER").astype(float)
    g["gap"] = (g.projection - g.line).abs()
    a["calibration"] = [calib(g.p, g.y, "All prop lines")] + [calib(g[g.stat == s].p, g[g.stat == s].y, f"stat {s}") for s in sorted(g.stat.unique())]
    a["near_line"] = [calib(g[(g.gap > lo) & (g.gap <= hi)].p, g[(g.gap > lo) & (g.gap <= hi)].y, f"line {lo}-{hi} from projection")
                      for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 100))]
    q = g[g.over_price0.notna()].copy()
    q["mk"], q["spr"] = (q.over_price0 + 1 - q.under_price0) / 2, q.over_price0 + q.under_price0 - 1
    a["vs_market"] = vs_market(q.p, q.mk, q.y, q.spr, "Polymarket prop prices")
    sides = pd.concat([pd.DataFrame({"p": q.p, "price": q.over_price0, "win": q.y, "spread": q.spr}),
                       pd.DataFrame({"p": 1 - q.p, "price": q.under_price0, "win": 1 - q.y, "spread": q.spr})])
    a["bets"] = [bet_sim(sides, "All books"), bet_sim(sides[sides.spread < 0.10], "Tight books (under 10¢)")]
    a["slips"] = slip_sim(mem("nba", "picker_slips.csv.gz"), leg_rates(g.p.values, g.y.values), "NBA Picker slips")
    a["integrity"] = integrity(log, "date", "result", "prop_log", "tip_utc", keys=["game_id", "player_id", "stat", "line"])
    return a


def nhl():
    a = {}
    log = mem("nhl", "prop_log.csv.gz")
    g = log[log.result.isin(["OVER", "UNDER"])].copy()
    g["p"], g["y"] = g.p_over, (g.result == "OVER").astype(float)
    g["gap"] = (g.projection - g.line).abs()
    a["calibration"] = [calib(g.p, g.y, "All prop lines")] + [calib(g[g.stat == s].p, g[g.stat == s].y, f"stat {s}") for s in sorted(g.stat.unique())]
    a["near_line"] = [calib(g[(g.gap > lo) & (g.gap <= hi)].p, g[(g.gap > lo) & (g.gap <= hi)].y, f"line {lo}-{hi} from projection")
                      for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 100))]
    gl = mem("nhl", "game_log.csv.gz")
    gg = gl[gl.result_home_win.notna()]
    a["games_calibration"] = calib(gg.p_home0.fillna(gg.p_home), gg.result_home_win, "Game winners")
    m = gg[gg.market_home0.notna()]
    a["vs_market"] = vs_market(m.p_home0, m.market_home0, m.result_home_win, None, "Polymarket moneylines (midpoint)")
    a["slips"] = slip_sim(mem("nhl", "picker_slips.csv.gz"), leg_rates(g.p.values, g.y.values), "NHL Picker slips")
    a["integrity"] = [integrity(log, "date", "result", "prop_log", keys=["game_id", "player_id", "stat", "line"]),
                      integrity(gl, "date", "result_home_win", "game_log", "tip_utc", keys=["game_id"])]
    return a


def cbb():
    a = {}
    log = mem("cbb", "pred_log.csv.gz")
    g = log[log.act_margin.notna() & (log.act_margin != 0)]
    a["calibration"] = [calib(d.p_home0, (d.act_margin > 0).astype(float), f"{lg.upper()} · {seg}") for (lg, seg), d in g.groupby(["league", "segment"])]
    f = g[(g.segment == "Full Game") & g.market_home0.notna()]
    a["vs_market"] = [vs_market(d.p_home0, d.market_home0, (d.act_margin > 0).astype(float), None, f"{lg.upper()} moneylines")
                      for lg, d in f.groupby("league")]
    sd = mem("cbb", "market_sides.csv.gz")
    sd = sd[sd.result.notna()] if len(sd) else sd
    if len(sd):
        a["sides_calibration"] = [calib(d.p_bot0, d.result, f"{lg.upper()} Polymarket {k}s") for (lg, k), d in sd.groupby(["league", "kind"])]
        a["sides_vs_market"] = [vs_market(d.p_bot0, d.market0, d.result, None, f"{lg.upper()} {k}s") for (lg, k), d in sd.groupby(["league", "kind"])]
    # buy the moneyline side the bot favours over the midpoint (no buy price is logged, so the midpoint stands in: optimistic)
    sides = pd.concat([pd.DataFrame({"p": f.p_home0, "price": f.market_home0, "win": (f.act_margin > 0).astype(float)}),
                       pd.DataFrame({"p": 1 - f.p_home0, "price": 1 - f.market_home0, "win": (f.act_margin < 0).astype(float)})])
    a["bets"] = [bet_sim(sides, "Moneylines at the midpoint (no spread paid)", rule=False)]
    a["integrity"] = integrity(log, "date", "act_margin", "pred_log", "tip_utc", keys=["league", "game_id", "segment"])
    return a


def nfl():
    a = {}
    gp = mem("nfl", "game_predictions.csv.gz")
    g = gp[gp.actual_margin.notna() & (gp.actual_margin != 0)]
    live = g[g.source != "backfill"] if "source" in g else g
    for name, d in (("All graded games (back-filled + live)", g), ("Live games only", live)):
        a.setdefault("calibration", []).append(calib(d.home_win_prob, (d.actual_margin > 0).astype(float), name))
    a["vs_market"] = vs_market(g.home_win_prob, g.vegas_home_prob, (g.actual_margin > 0).astype(float), None, "Vegas moneyline (no-vig)")
    ats = g[g.vegas_spread.notna() & ((g.actual_margin + 0) != -g.vegas_spread * -1)]
    cover = (g.actual_margin - g.vegas_spread)  # nflverse spread_line: home favoured by this many
    side = np.sign(g.stats_margin - g.vegas_spread)
    ok = (cover != 0) & (side != 0)
    a["ats"] = {"games": int(ok.sum()), "stats_model_right_pct": round(100 * float((np.sign(cover[ok]) == side[ok]).mean()), 1),
                "note": "the stats-only margin against the Vegas spread; 52.4% breaks even at -110"}
    tot = (g.actual_total - g.vegas_total)
    ts = np.sign(g.stats_total - g.vegas_total)
    ok2 = (tot != 0) & (ts != 0) & g.vegas_total.notna()
    a["totals"] = {"games": int(ok2.sum()), "stats_model_right_pct": round(100 * float((np.sign(tot[ok2]) == ts[ok2]).mean()), 1)}
    del ats
    mb = mem("nfl", "market_bets.csv.gz")
    mb = mb[mb.result.isin([0, 1]) & mb.entry_prob.notna() & mb.entry_price.notna()].drop_duplicates("market_id")
    a["market_calibration"] = [calib(d.entry_prob, d.result, f"Polymarket {t}") for t, d in mb.groupby("type")]
    a["vs_market_by_type"] = [vs_market(d.entry_prob, d.entry_price, d.result, None, f"Polymarket {t}") for t, d in mb.groupby("type")]
    sides = pd.DataFrame({"p": mb.entry_prob, "price": mb.entry_price, "win": mb.result.astype(float), "type": mb.type})
    a["bets"] = [bet_sim(sides, "All Polymarket sides (entry price)")] + [bet_sim(d, f"{t}") for t, d in sides.groupby("type")]
    sp = mem("nfl", "suggested_picks.csv.gz")
    sp = sp[sp.result.isin(["HIT", "MISS"])]
    a["suggested_picks"] = calib(sp.lean_pct / 100 if sp.lean_pct.max() > 1 else sp.lean_pct, (sp.result == "HIT").astype(float), "Suggested picks (lean %)")
    pp = mem("nfl", "prop_predictions.csv.gz")
    pp = pp[pp.actual.notna()]
    a["projection_miss"] = (pp.assign(miss=(pp.actual - pp.projection).abs(), bias=pp.actual - pp.projection)
                            .groupby("stat").agg(n=("miss", "size"), avg_miss=("miss", "mean"), bias=("bias", "mean")).round(2).reset_index().to_dict("records"))
    legs_p, legs_y = [], []
    for r in mem("nfl", "picker_slips.csv.gz").itertuples():
        if getattr(r, "status", "") == "settled" and isinstance(r.leg_results, str):
            for L, x in zip(json.loads(r.legs), r.leg_results.split(",")):
                if x.strip() in ("HIT", "MISS"):
                    p = float(L.get("p", np.nan))
                    legs_p.append(p if L.get("pick", "OVER") == "OVER" else 1 - p)
                    legs_y.append(float((x.strip() == "HIT") == (L.get("pick", "OVER") == "OVER")))
    a["slips"] = slip_sim(mem("nfl", "picker_slips.csv.gz"), leg_rates(np.array(legs_p), np.array(legs_y)) if legs_p else (lambda x: x), "NFL Picker slips")
    a["integrity"] = [integrity(gp, "first_logged", "actual_margin", "game_predictions", keys=["game_id"]),
                      integrity(sp, "kickoff", "result", "suggested_picks", keys=["game_id", "player_id", "stat"])]
    return a


def soccer():
    a = {}
    log = mem("soccer", "pred_log.csv.gz")
    g = log[log.hs.notna()]
    hit = lambda s: s.map(lambda v: np.nan if pd.isna(v) else float(str(v) in ("True", "1.0", "1")))  # noqa: E731
    a["live"] = {"logged": len(log), "graded": len(g)}
    if len(g):
        a["calibration"] = [calib(g.spread_p, hit(g.spread_hit), "Spread picks"), calib(g.tt_p, hit(g.tt_hit), "Team-total picks")]
    a["integrity"] = integrity(log, "date", "hs", "pred_log", keys=["id"])
    return a


for name, fn in (("NBA", nba), ("NHL", nhl), ("College", cbb), ("NFL", nfl), ("Soccer", soccer)):
    try:
        audit[name] = fn()
    except Exception as e:  # noqa: BLE001 - one sheet failing must not stop the others
        audit[name] = {"error": f"{type(e).__name__}: {e}"}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "audit.json").write_text(json.dumps(audit, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps(audit, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:60000])
