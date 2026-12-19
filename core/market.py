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
# History. Nov 26, 2026: graded bets lost money on heavy favourites and on very wide gaps, so the rule became "a 6-12 point
# raw gap and a 15-75c price". Dec 3, 2026 audit: that rule still lost (NFL -20% on 347 bets; NBA +1-3% with a 90% range
# through zero). Its flaws: it judged the bot's RAW chance, ignoring the market weight each bot learned (a bot that has learned
# to trust the market made its biggest bets exactly where it trusts itself least); its weekly tuner picked the best of 48
# settings on the same bets it then reported; and it let several lines on one game through, all riding on one call.
# The rule now:
#   * judges the ANCHORED edge: the chance after blending toward the market by the bot's learned weight, minus the buy price
#     (BET_MIN_EDGE or more). A bot that has learned to trust the market gets few or no bets, automatically;
#   * still refuses raw gaps over BET_MAX_GAP (more often a model miss) and prices outside BET_MIN_PRICE-BET_MAX_PRICE, and
#     needs a real two-sided book;
#   * is tuned on older graded bets and must also win on the newest ones it was not tuned on (tune_rule);
#   * pauses itself when its own graded bets have clearly lost (90% range of the ROI below zero on RULE_MIN_N+ bets);
#   * one bet per game in the Best Bets tabs (best_bets_tab).
# Dec 19, 2026 review: the default's 12-point raw-gap cap threw away the bets that made money. On 1,581 graded college
# moneylines the sides with a raw gap over 12 returned +12.5% (+9.2% on the older 70%, +20.7% on the newest 30%) with
# +4.9 pts of CLV, while the 6-12 band the CLV report showed returned -0.3%. The tuner could not find this: its grid stopped
# at a 15-point cap and its edge steps stopped at 6 points. The grid now reaches a 30-point cap (past that a gap is treated
# as a data error, as before) and edges up to 8 points, still checked on the newest bets it never saw. It also ranks the
# candidates by ROI less one standard error instead of raw ROI, so it stops picking narrow bands that won on a few lucky bets
# (on the college history the old ranking chose a 188-bet band that went on to lose 8.7% on the newest bets; the new one
# chooses a 404-bet band, +5.9%, that returned +6.3% on 176 newer bets it never saw, against -0.6% for the default). The CLV report's
# "Bet rule" row also graded the old raw-gap rule, not the anchored one in use; callers now pass the anchored chances.
BET_MIN_EDGE = float(os.environ.get("BET_MIN_EDGE", 0.025))
BET_MIN_GAP = float(os.environ.get("BET_MIN_GAP", 0.06))   # only used where a caller has no anchored chance (the old raw rule)
BET_MAX_GAP = float(os.environ.get("BET_MAX_GAP", 0.12))
BET_MIN_PRICE = float(os.environ.get("BET_MIN_PRICE", 0.15))
BET_MAX_PRICE = float(os.environ.get("BET_MAX_PRICE", 0.75))
PAUSED = False        # set by load_rule when the bot's own graded rule bets have clearly lost money
PAUSE_NOTE = ""
# A price only means something when the book is two-sided: most Polymarket player props are quoted with a buy price far
# above the sell price (median gap 31 cents on 3,034 graded NBA lines). There the midpoint is a placeholder, not the
# market's view: on lines with a gap of 10 cents or less the market beat the NBA bot (log loss 0.338 vs 0.354 at 6c,
# fitted bot weight 0.25), while on all lines the junk midpoints made the bot look far better (0.45 vs 0.59, weight 1.0).
MAX_BOOK_SPREAD = float(os.environ.get("MAX_BOOK_SPREAD", 0.10))


def real_book(spread):
    """True where the bid/ask gap (buy price of one side + buy price of the other - 1) is small enough to be a real price.
    Unknown gaps count as real (callers without book data keep the old behaviour)."""
    s = np.asarray(spread if spread is not None else np.nan, float)
    return ~(s > MAX_BOOK_SPREAD + 1e-9)


def _edge(p_raw, price, p_adj):
    p_raw, price = np.asarray(p_raw, float), np.asarray(price, float)
    gap = p_raw - price
    edge = gap if p_adj is None else np.asarray(p_adj, float) - price
    lo = BET_MIN_GAP if p_adj is None else BET_MIN_EDGE
    return gap, edge, lo


def bet_ok(p_raw, price, spread=None, p_adj=None):
    """True where the side passes the bet rule. p_raw: the bot's own chance; p_adj: the chance after anchoring to the market
    (the edge is judged on it; without it the old raw-gap rule applies); price: cost to buy (0-1); spread: the book's
    bid/ask gap (0-1), when known."""
    gap, edge, lo = _edge(p_raw, price, p_adj)
    price = np.asarray(price, float)
    ok = ((edge >= lo - 1e-9) & (gap > 0) & (gap <= BET_MAX_GAP + 1e-9) & (price >= BET_MIN_PRICE) & (price <= BET_MAX_PRICE)
          & real_book(spread))
    return ok & (not PAUSED)


def bet_verdict(p_raw, price, spread=None, p_adj=None) -> list:
    """'Bet' or the reason a side is not bet, for the sheets' Bet? column."""
    gap, edge, lo = _edge(p_raw, price, p_adj)
    price = np.asarray(price, float)
    spreads = np.broadcast_to(np.asarray(spread if spread is not None else np.nan, float), price.shape)
    out = []
    for g, e, c, s in zip(np.atleast_1d(gap), np.atleast_1d(edge), np.atleast_1d(price), np.atleast_1d(spreads)):
        if not (g == g and c == c):
            out.append("")
        elif s > MAX_BOOK_SPREAD + 1e-9:
            out.append(f"No: thin market (buy/sell gap over {100 * MAX_BOOK_SPREAD:g}c)")
        elif c > BET_MAX_PRICE:
            out.append(f"No: heavy favourite (over {100 * BET_MAX_PRICE:g}c)")
        elif c < BET_MIN_PRICE:
            out.append(f"No: long shot (under {100 * BET_MIN_PRICE:g}c)")
        elif g > BET_MAX_GAP + 1e-9:
            out.append(f"No: gap over {100 * BET_MAX_GAP:g} pts (likely model miss)")
        elif g <= 0:
            out.append("No: bot sides with the market")
        elif e < lo - 1e-9:
            out.append(f"No: edge after anchoring under {100 * lo:g} pts" if p_adj is not None else f"No: gap under {100 * lo:g} pts")
        elif PAUSED:
            out.append("No: bets paused (" + PAUSE_NOTE + ")")
        else:
            out.append("Bet")
    return out


EDGE_BINS = [(-1.0, 0.0, "Bot disagreed the other way"), (0.0, 0.03, "0-3 pts"), (0.03, 0.06, "3-6 pts"),
             (0.06, 0.10, "6-10 pts"), (0.10, 1.0, "10+ pts")]


def rule_label() -> str:
    return (f"Bet rule: anchored edge {100 * BET_MIN_EDGE:g}+ pts, raw gap up to {100 * BET_MAX_GAP:g}, "
            f"price {100 * BET_MIN_PRICE:g}-{100 * BET_MAX_PRICE:g}c" + (" (PAUSED)" if PAUSED else ""))


def rule_note() -> str:
    """The Best Bets tab's message when nothing passes."""
    if PAUSED:
        return f"Bets paused: {PAUSE_NOTE}. Sides are still priced and graded, and bets resume once the rule earns it back."
    return (f"Nothing passes the bet rule right now (an edge of {100 * BET_MIN_EDGE:g}+ points after anchoring to the market, a raw gap "
            f"under {100 * BET_MAX_GAP:g} points, a price of {100 * BET_MIN_PRICE:g}-{100 * BET_MAX_PRICE:g} cents and a real two-sided "
            "book). Check back after the next run.")


BET_RULE_LABEL = rule_label()


# ------------------------------------------------------------------ the bet rule, tuned from each bot's own results
RULE_GRID = {"min_edge": (0.015, 0.025, 0.04, 0.06, 0.08), "max_gap": (0.08, 0.12, 0.15, 0.20, 0.30),
             "max_price": (0.60, 0.65, 0.75)}
RULE_VERSION = 3       # bump when the grid changes, so every bot re-tunes on its next run instead of waiting out the week
RULE_MIN_N = 100       # graded bets before a tuned rule can replace the default, or a losing record can pause betting
RULE_MIN_GAIN = 0.03   # ROI a tuned rule must beat the default's by, on the newest bets it was NOT tuned on
RULE_HOLDOUT = 0.3     # newest share of graded bets kept back to check the tuned rule
RULE_EVERY_DAYS = 6
DEFAULT_RULE = {"min_edge": 0.025, "max_gap": 0.12, "max_price": 0.75}


def load_rule(path: Path) -> dict:
    """Use the rule a bot tuned for itself (saved by tune_rule) unless the BET_* environment variables set one by hand;
    pause betting when tune_rule found the bot's own rule bets clearly losing."""
    global BET_MIN_EDGE, BET_MAX_GAP, BET_MAX_PRICE, BET_RULE_LABEL, PAUSED, PAUSE_NOTE
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if r.get("version", 1) < 2:  # a rule tuned on the old raw-gap scale does not apply to the anchored edge
        return {}
    if not any(os.environ.get(k) for k in ("BET_MIN_EDGE", "BET_MAX_GAP", "BET_MAX_PRICE")) and r.get("tuned"):
        BET_MIN_EDGE, BET_MAX_GAP, BET_MAX_PRICE = r["min_edge"], r["max_gap"], r["max_price"]
    PAUSED = bool(r.get("paused")) and not os.environ.get("BET_NO_PAUSE")
    PAUSE_NOTE = r.get("pause_note", "")
    BET_RULE_LABEL = rule_label()
    return r


def _roi_band(roi, runs=2000, seed=7):
    roi = np.asarray(roi, float)
    if len(roi) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = roi[rng.integers(0, len(roi), (runs, len(roi)))].mean(axis=1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def tune_rule(path: Path, p0, price0, won, spread=None, p_adj=None, force=False) -> dict:
    """Once a week: look for the edge and price limits that made the most money on the older graded bets (ROI less one standard
    error, so bigger samples win ties with luckier small ones), and keep
    them only if they also beat the default on the newest RULE_HOLDOUT of bets they never saw. Then grade the rule in use on
    every graded bet: if it has clearly lost (90% range of its ROI below zero on RULE_MIN_N+ bets) betting pauses.
    Rows must be in the order the bets were made. p_adj: anchored chances (default: p0). Saved to `path` for load_rule."""
    import datetime as _dt
    path = Path(path)
    if not force:
        try:
            old = json.loads(path.read_text())
            age = (_dt.datetime.now(_dt.timezone.utc) - _dt.datetime.fromisoformat(old["at"])).days
            if age < RULE_EVERY_DAYS and old.get("version", 1) >= RULE_VERSION:
                return old
        except (OSError, ValueError, KeyError):
            pass
    d = pd.DataFrame({"p": p0, "a": p_adj if p_adj is not None else p0, "c": price0, "y": won,
                      "s": spread if spread is not None else np.nan}).dropna(subset=["p", "a", "c", "y"])
    d = d[d.y.isin([0, 1]) & real_book(d.s.values)].reset_index(drop=True)
    d["roi"] = np.where(d.y == 1, 1 / d.c - 1, -1)
    gap, edge = d.p - d.c, d.a - d.c

    def mask(r, rows):
        return ((edge >= r["min_edge"] - 1e-9) & (gap > 0) & (gap <= r["max_gap"] + 1e-9) & (d.c >= BET_MIN_PRICE)
                & (d.c <= r["max_price"] + 1e-9) & rows)

    cut = int(len(d) * (1 - RULE_HOLDOUT))
    train, test, every = d.index < cut, d.index >= cut, d.index >= 0
    best, base_test = None, mask(DEFAULT_RULE, test)
    base_roi = float(d.roi[base_test].mean()) if base_test.any() else float("nan")
    for lo in RULE_GRID["min_edge"]:
        for hi in RULE_GRID["max_gap"]:
            for cap in RULE_GRID["max_price"]:
                r = {"min_edge": lo, "max_gap": hi, "max_price": cap}
                m = mask(r, train)
                if m.sum() < RULE_MIN_N * (1 - RULE_HOLDOUT):
                    continue
                x = d.roi[m]
                roi = float(x.mean())
                # rank by the ROI less one standard error: a band that won on 400 bets beats one that won a little more on 80
                score = roi - float(x.std()) / np.sqrt(len(x))
                if best is None or score > best["train_score"]:
                    best = {**r, "train_n": int(m.sum()), "train_roi": roi, "train_score": score}
    tuned = False
    if best is not None:
        mt = mask(best, test)
        best["check_n"], best["check_roi"] = int(mt.sum()), float(d.roi[mt].mean()) if mt.any() else float("nan")
        tuned = (best["check_n"] >= 30 and best["check_roi"] > 0
                 and best["check_roi"] >= (base_roi if base_roi == base_roi else -1.0) + RULE_MIN_GAIN)
    rule = {k: best[k] for k in DEFAULT_RULE} if tuned else dict(DEFAULT_RULE)
    m = mask(rule, every)
    n, roi = int(m.sum()), float(d.roi[m].mean()) if m.any() else float("nan")
    lo90, hi90 = _roi_band(d.roi[m].values)
    paused = n >= RULE_MIN_N and hi90 == hi90 and hi90 < 0
    note = f"its {n} graded bets returned {100 * roi:+.0f}% (90% range {100 * lo90:+.0f}% to {100 * hi90:+.0f}%)" if n else ""
    out = {**rule, "tuned": tuned, "version": RULE_VERSION, "n": n, "roi": roi, "roi_90": [lo90, hi90], "paused": bool(paused),
           "pause_note": note if paused else "", "graded": int(len(d)), "default_check_roi": base_roi,
           "candidate": best, "at": _dt.datetime.now(_dt.timezone.utc).isoformat()}

    def clean(v):
        if isinstance(v, float) and v != v:
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    out = clean(out)
    path.write_text(json.dumps(out))
    print(f"Bet rule: {'tuned to' if tuned else 'default kept,'} anchored edge {100 * rule['min_edge']:g}+ pts, raw gap up to "
          f"{100 * rule['max_gap']:g}, price up to {100 * rule['max_price']:g}c; {n} graded bets inside, ROI {roi:+.3f}"
          + (" -> PAUSED" if paused else ""))
    return out


def clv_table(p0, price0, close_fair, result=None, entry_fair=None, p_adj=None) -> pd.DataFrame:
    """Closing line value by the size of the bot's edge when it first priced the side.

    p0          the bot's chance for the side it would take, when first logged
    price0      the price to buy that side then (0-1)
    close_fair  the market's no-vig chance for that side at the last price before the game
    result      1 / 0 for a graded win / loss (optional)
    entry_fair  the no-vig chance at entry, when the closing figure is one too (default: price0). Compare like with like:
                a buy price at entry against a midpoint at close would show the bid/ask spread as a fake loss.
    p_adj       the anchored chance (blended toward the market by the bot's learned weight), so the "Bet rule" row grades the
                rule the bot really bets with; without it that row falls back to the old raw-gap rule.

    CLV is close_fair - price0 in probability points: positive means the market later agreed with the bot."""
    d = pd.DataFrame({"p0": p0, "price0": price0, "close": close_fair, "y": result if result is not None else np.nan,
                      "entry": entry_fair if entry_fair is not None else price0,
                      "adj": p_adj if p_adj is not None else np.nan}).dropna(subset=["p0", "price0", "close", "entry"])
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
    ok = np.asarray(bet_ok(d.p0, d.price0, p_adj=d.adj.values if p_adj is not None else None), bool)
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


def fair_price(market_id, price) -> pd.Series:
    """The market's own chance for each side: its buy price with the spread taken out (price / the two sides' buy prices
    summed), where both sides of the market are listed; the buy price itself where only one side is. Learning how far to
    trust the bot against the BUY price makes the market look worse than it is (every side costs a little more than its
    chance), so the bot ends up trusting itself too much; fit and blend against this instead, and keep the buy price for
    the edge and the payout."""
    df = pd.DataFrame({"m": pd.Series(market_id).astype(str).values, "p": pd.Series(price, dtype=float).values})
    g = df.groupby("m").p
    tot, n = g.transform("sum"), g.transform("size")
    return pd.Series(np.where((n == 2) & (tot > 0), df.p / tot, df.p), index=pd.Series(price).index)


def best_bets_tab(edges: pd.DataFrame, pick, min_liquidity: float, empty_note: str) -> pd.DataFrame:
    """A sheet's Best Bets tab: only the sides that pass the bet rule, with enough liquidity, in start-time order.
    pick(edges) -> the text of each pick. Needs Tip (CT), tip_utc, Price ¢, Adjusted Chance %, Edge (pts), Pays per $1,
    Liquidity $ and Bet? columns."""
    if edges is None or edges.empty or "Bet?" not in edges:
        return pd.DataFrame({"Note": [empty_note]})
    e = edges[edges["Bet?"].eq("Bet") & (edges["Liquidity $"].fillna(0) >= min_liquidity)].copy()
    if e.empty:
        return pd.DataFrame({"Note": [empty_note]})
    # one bet per game (per player for props): several lines on one game all ride on the same call
    key = "game_id" if "game_id" in e else ("player_id" if "player_id" in e else None)
    if key:
        e = e.sort_values("Edge (pts)", ascending=False).drop_duplicates(key)
    e["Pick"] = pick(e)
    e = e.sort_values(["tip_utc", "Edge (pts)"], ascending=[True, False])
    return pd.DataFrame({
        "Tip (CT)": e["Tip (CT)"], "Pick": e.Pick, "Price ¢": e["Price ¢"], "Chance %": e["Adjusted Chance %"],
        "Edge (pts)": e["Edge (pts)"], "Pays per $1": e["Pays per $1"],
        "Expected Return per $1": (e["Adjusted Chance %"] / e["Price ¢"]).round(3), "Liquidity $": e["Liquidity $"],
    }).reset_index(drop=True)
