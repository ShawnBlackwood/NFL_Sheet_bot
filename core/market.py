"""Anchor model probabilities to the market, and check them against the closing price.

Two ideas, shared by every sport:
  blend(p_model, p_market, w)   move from the market price toward the model by a weight w on the log-odds scale.
                                w = 0 is "trust the market", w = 1 is "trust the model". A model that disagrees with an efficient
                                market is mostly wrong, so w is learned from graded history and pulled toward a cautious default
                                until there is enough of it (weight()).
  clv_table(...)                closing line value: did the market move toward the side the bot took after it took it? It needs far
                                fewer bets than profit to show whether an edge is real."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_W = 0.35   # cautious: a third of the way from the market to the model until history says otherwise
PRIOR_N = 300      # graded rows that count as much as the default


def logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def blend(p_model, p_market, w):
    """Probability after moving the fraction w of the way (in log-odds) from the market to the model."""
    pm, pk = logit(p_model), logit(p_market)
    return sigmoid(pk + w * (pm - pk))


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_weight(p_model, p_market, y) -> dict:
    """The blend weight with the lowest log loss on graded results (pushes at 0.5 and missing values are dropped)."""
    d = pd.DataFrame({"m": p_model, "k": p_market, "y": y}).dropna()
    d = d[d.y.isin([0, 1])]
    if len(d) < 30:
        return {"n": len(d), "w_hat": None}
    grid = np.arange(0, 1.51, 0.05)
    losses = [log_loss(blend(d.m, d.k, w), d.y) for w in grid]
    return {"n": int(len(d)), "w_hat": float(grid[int(np.argmin(losses))]), "ll_market": log_loss(d.k, d.y),
            "ll_model": log_loss(d.m, d.y), "ll_best": float(min(losses))}


def weight(path: Path, p_model, p_market, y, default: float = DEFAULT_W, save: bool = True) -> float:
    """The blend weight to use now: the fitted one pulled toward the default by how little history there is.
    Saved to `path` (JSON) so the sheet and later runs can report it."""
    fit = fit_weight(p_model, p_market, y)
    n, w_hat = fit["n"], fit.get("w_hat")
    w = default if w_hat is None else float(np.clip((w_hat * n + default * PRIOR_N) / (n + PRIOR_N), 0.0, 1.0))
    if save:
        Path(path).write_text(json.dumps({**fit, "w": w, "default": default}))
    return w


def read_weight(path: Path, default: float = DEFAULT_W) -> float:
    try:
        return float(json.loads(Path(path).read_text())["w"])
    except (OSError, ValueError, KeyError):
        return default


# ---------------------------------------------------------------- the bet rule
# Graded results (Nov 26, 2026: NBA 60 bets, NHL 10, college 161) showed every sheet predicting better than Polymarket
# but losing money on its bets: ROI -29% (NBA), -13% (NHL), -10% (college). The losses came from two places:
#   * heavy favourites (75-95 cents), where a win pays little and one miss wipes out several wins, and
#   * very wide gaps between the bot and the market, which are more often a model miss than a mispriced line.
# The only band that made money was a moderate gap (college: 6-10 points, +48% on 38 bets). So a side is only bet
# when the bot's raw chance beats the price by BET_MIN_GAP to BET_MAX_GAP and the price is BET_MIN_PRICE to
# BET_MAX_PRICE. Everything else is still shown and still graded, so the CLV Report keeps checking the rule.
BET_MIN_GAP = float(os.environ.get("BET_MIN_GAP", 0.06))
BET_MAX_GAP = float(os.environ.get("BET_MAX_GAP", 0.12))
BET_MIN_PRICE = float(os.environ.get("BET_MIN_PRICE", 0.15))
BET_MAX_PRICE = float(os.environ.get("BET_MAX_PRICE", 0.75))
# A price only means something when the book is two-sided: most Polymarket player props are quoted with a buy price far
# above the sell price (median gap 31 cents on 3,034 graded NBA lines). There the midpoint is a placeholder, not the
# market's view: on lines with a gap of 10 cents or less the market beat the NBA bot (log loss 0.338 vs 0.354 at 6c,
# fitted bot weight 0.25), while on all lines the junk midpoints made the bot look far better (0.45 vs 0.59, weight 1.0).
MAX_BOOK_SPREAD = float(os.environ.get("MAX_BOOK_SPREAD", 0.10))
BET_RULE_LABEL = (f"Bet rule: gap {100 * BET_MIN_GAP:g}-{100 * BET_MAX_GAP:g} pts, "
                  f"price {100 * BET_MIN_PRICE:g}-{100 * BET_MAX_PRICE:g}c")


def real_book(spread):
    """True where the bid/ask gap (buy price of one side + buy price of the other - 1) is small enough to be a real price.
    Unknown gaps count as real (callers without book data keep the old behaviour)."""
    s = np.asarray(spread if spread is not None else np.nan, float)
    return ~(s > MAX_BOOK_SPREAD + 1e-9)


def bet_ok(p_raw, price, spread=None):
    """True where the side passes the bet rule. p_raw: the bot's own chance (before anchoring); price: cost to buy (0-1);
    spread: the book's bid/ask gap (0-1), when known."""
    p_raw, price = np.asarray(p_raw, float), np.asarray(price, float)
    gap = p_raw - price
    return ((gap >= BET_MIN_GAP - 1e-9) & (gap <= BET_MAX_GAP + 1e-9) & (price >= BET_MIN_PRICE) & (price <= BET_MAX_PRICE)
            & real_book(spread))


def bet_verdict(p_raw, price, spread=None) -> list:
    """'Bet' or the reason a side is not bet, for the sheets' Bet? column."""
    out = []
    p_raw, price = np.asarray(p_raw, float), np.asarray(price, float)
    spreads = np.broadcast_to(np.asarray(spread if spread is not None else np.nan, float), p_raw.shape)
    for p, c, s in zip(p_raw, price, spreads):
        gap = p - c
        if not (p == p and c == c):
            out.append("")
        elif s > MAX_BOOK_SPREAD + 1e-9:
            out.append(f"No: thin market (buy/sell gap over {100 * MAX_BOOK_SPREAD:g}c)")
        elif c > BET_MAX_PRICE:
            out.append(f"No: heavy favourite (over {100 * BET_MAX_PRICE:g}c)")
        elif c < BET_MIN_PRICE:
            out.append(f"No: long shot (under {100 * BET_MIN_PRICE:g}c)")
        elif gap > BET_MAX_GAP + 1e-9:
            out.append(f"No: gap over {100 * BET_MAX_GAP:g} pts (likely model miss)")
        elif gap < BET_MIN_GAP - 1e-9:
            out.append("No: bot sides with the market" if gap <= 0 else f"No: gap under {100 * BET_MIN_GAP:g} pts")
        else:
            out.append("Bet")
    return out


EDGE_BINS = [(-1.0, 0.0, "Bot disagreed the other way"), (0.0, 0.03, "0-3 pts"), (0.03, 0.06, "3-6 pts"),
             (0.06, 0.10, "6-10 pts"), (0.10, 1.0, "10+ pts")]


def rule_label() -> str:
    return (f"Bet rule: gap {100 * BET_MIN_GAP:g}-{100 * BET_MAX_GAP:g} pts, "
            f"price {100 * BET_MIN_PRICE:g}-{100 * BET_MAX_PRICE:g}c")


# ------------------------------------------------------------------ the bet rule, tuned from each bot's own results
RULE_GRID = {"min_gap": (0.03, 0.04, 0.06, 0.08), "max_gap": (0.10, 0.12, 0.15, 0.20), "max_price": (0.65, 0.75, 0.85)}
RULE_MIN_N = 100       # graded bets a tuned rule needs before it replaces the default
RULE_MIN_GAIN = 0.03   # and the ROI it must beat the default's by (3 points), so noise does not move it
RULE_EVERY_DAYS = 6


def load_rule(path: Path) -> dict:
    """Use the rule a bot tuned for itself (saved by tune_rule) unless the BET_* environment variables set one by hand."""
    global BET_MIN_GAP, BET_MAX_GAP, BET_MAX_PRICE, BET_RULE_LABEL
    if any(os.environ.get(k) for k in ("BET_MIN_GAP", "BET_MAX_GAP", "BET_MAX_PRICE")):
        return {}
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if r.get("tuned"):
        BET_MIN_GAP, BET_MAX_GAP, BET_MAX_PRICE = r["min_gap"], r["max_gap"], r["max_price"]
        BET_RULE_LABEL = rule_label()
    return r


def tune_rule(path: Path, p0, price0, won, spread=None) -> dict:
    """Once a week, look for the gap and price limits that would have made the most money on this bot's graded bets.
    It replaces the default only with RULE_MIN_N+ bets inside it and an ROI at least RULE_MIN_GAIN better; otherwise the
    default stays. Saved to `path` (JSON) and used by load_rule on the next run."""
    import datetime as _dt
    path = Path(path)
    try:
        old = json.loads(path.read_text())
        age = (_dt.datetime.now(_dt.timezone.utc) - _dt.datetime.fromisoformat(old["at"])).days
        if age < RULE_EVERY_DAYS:
            return old
    except (OSError, ValueError, KeyError):
        pass
    d = pd.DataFrame({"p": p0, "c": price0, "y": won, "s": spread if spread is not None else np.nan}).dropna(subset=["p", "c", "y"])
    d = d[d.y.isin([0, 1]) & real_book(d.s.values)]
    d["roi"] = np.where(d.y == 1, 1 / d.c - 1, -1)
    gap = d.p - d.c

    def score(lo, hi, cap):
        m = (gap >= lo - 1e-9) & (gap <= hi + 1e-9) & (d.c >= BET_MIN_PRICE) & (d.c <= cap + 1e-9)
        return int(m.sum()), float(d.roi[m].mean()) if m.any() else float("nan")

    n0, roi0 = score(0.06, 0.12, 0.75)
    floor = (roi0 if roi0 == roi0 else -1.0) + RULE_MIN_GAIN
    best = None
    for lo in RULE_GRID["min_gap"]:
        for hi in RULE_GRID["max_gap"]:
            for cap in RULE_GRID["max_price"]:
                n, roi = score(lo, hi, cap)
                if n >= RULE_MIN_N and roi == roi and roi > floor and (best is None or roi > best["roi"]):
                    best = {"min_gap": lo, "max_gap": hi, "max_price": cap, "n": n, "roi": roi, "tuned": True}
    if best is None:
        best = {"min_gap": 0.06, "max_gap": 0.12, "max_price": 0.75, "n": n0, "roi": roi0, "tuned": False}
    out = {**best, "graded": int(len(d)), "default_n": n0, "default_roi": roi0 if roi0 == roi0 else None,
           "at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
    out = {k: (None if isinstance(v, float) and v != v else v) for k, v in out.items()}
    path.write_text(json.dumps(out))
    print(f"Bet rule: {'tuned to' if best['tuned'] else 'default kept,'} gap {100 * best['min_gap']:g}-{100 * best['max_gap']:g} pts, "
          f"price up to {100 * best['max_price']:g}c ({out['n']} graded bets inside, ROI {out['roi']})")
    return out


def clv_table(p0, price0, close_fair, result=None, entry_fair=None) -> pd.DataFrame:
    """Closing line value by the size of the bot's edge when it first priced the side.

    p0          the bot's chance for the side it would take, when first logged
    price0      the price to buy that side then (0-1)
    close_fair  the market's no-vig chance for that side at the last price before the game
    result      1 / 0 for a graded win / loss (optional)
    entry_fair  the no-vig chance at entry, when the closing figure is one too (default: price0). Compare like with like:
                a buy price at entry against a midpoint at close would show the bid/ask spread as a fake loss.

    CLV is close_fair - price0 in probability points: positive means the market later agreed with the bot."""
    d = pd.DataFrame({"p0": p0, "price0": price0, "close": close_fair, "y": result if result is not None else np.nan,
                      "entry": entry_fair if entry_fair is not None else price0}).dropna(subset=["p0", "price0", "close", "entry"])
    if d.empty:
        return pd.DataFrame()
    d["edge0"] = d.p0 - d.price0
    d["clv"] = d.close - d.entry
    rows = []
    for lo, hi, label in [(-1.0, 1.0, "All")] + EDGE_BINS:
        s = d[(d.edge0 >= lo) & (d.edge0 < hi)] if label != "All" else d
        if s.empty:
            continue
        g = s[s.y.isin([0, 1])]
        rows.append({"Bot's edge when priced": label, "Sides": len(s), "Avg edge (pts)": round(100 * s.edge0.mean(), 1),
                     "Avg CLV (pts)": round(100 * s.clv.mean(), 2), "Market moved our way %": round(100 * (s.clv > 0).mean(), 1),
                     "Graded": len(g), "Won %": round(100 * g.y.mean(), 1) if len(g) else np.nan,
                     "ROI at entry price %": round(100 * float(np.mean(np.where(g.y == 1, 1 / g.price0 - 1, -1))), 1) if len(g) else np.nan})
    # The bet rule against everything else: the rule is only worth keeping if its rows beat the rest here.
    ok = bet_ok(d.p0, d.price0)
    for mask, label in ((ok, rule_label()), (~ok, "Outside the bet rule")):
        s = d[mask]
        if s.empty:
            continue
        g = s[s.y.isin([0, 1])]
        rows.append({"Bot's edge when priced": label, "Sides": len(s), "Avg edge (pts)": round(100 * s.edge0.mean(), 1),
                     "Avg CLV (pts)": round(100 * s.clv.mean(), 2), "Market moved our way %": round(100 * (s.clv > 0).mean(), 1),
                     "Graded": len(g), "Won %": round(100 * g.y.mean(), 1) if len(g) else np.nan,
                     "ROI at entry price %": round(100 * float(np.mean(np.where(g.y == 1, 1 / g.price0 - 1, -1))), 1) if len(g) else np.nan})
    return pd.DataFrame(rows)


def pair_spread(market_id, price) -> pd.Series:
    """Bid/ask gap of each two-outcome market, from the buy prices of its two sides (rows that share a market id):
    gap = buy price of side A + buy price of side B - 1. NaN where only one side is listed."""
    df = pd.DataFrame({"m": pd.Series(market_id).astype(str).values, "p": pd.Series(price, dtype=float).values})
    g = df.groupby("m").p
    tot, n = g.transform("sum"), g.transform("size")
    return pd.Series(np.where(n == 2, tot - 1, np.nan), index=pd.Series(price).index)


def best_bets_tab(edges: pd.DataFrame, pick, min_liquidity: float, empty_note: str) -> pd.DataFrame:
    """A sheet's Best Bets tab: only the sides that pass the bet rule, with enough liquidity, in start-time order.
    pick(edges) -> the text of each pick. Needs Tip (CT), tip_utc, Price ¢, Adjusted Chance %, Edge (pts), Pays per $1,
    Liquidity $ and Bet? columns."""
    if edges is None or edges.empty or "Bet?" not in edges:
        return pd.DataFrame({"Note": [empty_note]})
    e = edges[edges["Bet?"].eq("Bet") & (edges["Liquidity $"].fillna(0) >= min_liquidity)].copy()
    if e.empty:
        return pd.DataFrame({"Note": [empty_note]})
    e["Pick"] = pick(e)
    e = e.sort_values(["tip_utc", "Edge (pts)"], ascending=[True, False])
    return pd.DataFrame({
        "Tip (CT)": e["Tip (CT)"], "Pick": e.Pick, "Price ¢": e["Price ¢"], "Chance %": e["Adjusted Chance %"],
        "Edge (pts)": e["Edge (pts)"], "Pays per $1": e["Pays per $1"],
        "Expected Return per $1": (e["Adjusted Chance %"] / e["Price ¢"]).round(3), "Liquidity $": e["Liquidity $"],
    }).reset_index(drop=True)
