"""Totals vs Market: does the bot see something in game totals that the market's line misses?

Every sport feeds the same table: one row per graded game total with
  line    the market's total (sportsbook line, or the Polymarket line the bot priced)
  p_bot   the bot's chance of the Over at that line, made before the game
  p_mkt   the market's chance of the Over (0.5 for a sportsbook line, which is set to split the betting; the no-vig price on Polymarket)
  actual  the final total
  group   optional: a league, conference or other split
  game    optional: a game key, when one game has several lines (each game counts once in the verdicts)
and gets one tab back with five sections:
  Overall          games graded, how far totals land from the line on average, how often the Over hits, and whose chances were
                   sharper over every game (log loss: lower is better)
  Calibration      when the bot said 60% Over, did 60% go Over?
  Disagreement     games where the bot and the market differ by 5+, 10+ and 15+ points: how often the bot's side hit, the hit rate
                   needed to break even at the market's price, the profit per $1, and a verdict
  By group         the same disagreement test inside each league / conference / split
  By line          the same by the size of the line (low, middle, high totals)

Verdicts use a one-sided binomial test of the bot's hit rate against the break-even rate, so a hot streak in a handful of games is
not called an edge."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, poisson

BOOK_PRICE = 110 / 210  # the price of either side of a -110 sportsbook total: 52.4% to break even
MIN_GAMES = 25           # fewer graded games than this in a row is "too few to tell"
THRESHOLDS = (0.05, 0.10, 0.15)
COLS = ["Section", "Detail", "Games", "Lines", "Bot Chance %", "Market Chance %", "Over Hit %", "Bot Side Hit %", "Break-even %",
        "Profit per $1", "Verdict", "What It Means"]


def p_over_normal(proj, line, sd):
    """Chance the total goes over `line` when it is normal around the bot's projection (basketball, football)."""
    return 1 - norm.cdf((np.asarray(line, float) - np.asarray(proj, float)) / sd)


def p_over_poisson(mean, line):
    """Chance the total goes over a half-goal `line` when goals are Poisson around the bot's expected total (hockey, soccer)."""
    return 1 - poisson.cdf(np.floor(np.asarray(line, float)), np.asarray(mean, float))


def _prep(df):
    d = df.copy()
    for c in ("line", "p_bot", "actual"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["p_mkt"] = pd.to_numeric(d["p_mkt"], errors="coerce").fillna(0.5) if "p_mkt" in d else 0.5
    d = d.dropna(subset=["line", "p_bot", "actual"])
    d = d[d.actual != d.line]  # a push on a whole-number line pays nothing either way
    d["over"] = (d.actual > d.line).astype(float)
    d["bot_over"] = d.p_bot > d.p_mkt
    d["gap"] = (d.p_bot - d.p_mkt).abs()
    d["hit"] = np.where(d.bot_over, d.over, 1 - d.over)
    # what it costs to back the bot's side: the -110 price at a sportsbook, the market's chance (no vig) on Polymarket
    book = d["book"].fillna(True).astype(bool) if "book" in d else pd.Series(True, index=d.index)
    side_price = np.where(d.bot_over, d.p_mkt, 1 - d.p_mkt)
    d["price"] = np.where(book, BOOK_PRICE, np.clip(side_price, 0.02, 0.98))
    d["pnl"] = np.where(d.hit == 1, 1 / d.price - 1, -1.0)
    return d


def _loss(p, y):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _pct(x):
    return round(100 * float(x), 1) if x == x else None


def _games(d):
    """Distinct games: several lines from one game rise and fall together, so they count once."""
    return int(d.game.nunique()) if "game" in d else len(d)


def _verdict(d):
    n = _games(d)
    if n == 0:
        return "No games"
    if n < MIN_GAMES:
        return f"Too few games (need {MIN_GAMES})"
    k, be = int(round(d.hit.mean() * n)), float(d.price.mean())
    pv = binomtest(k, n, be, alternative="greater").pvalue
    if pv < 0.05:
        return "Real edge (bot beats the market)"
    if k / n > be:
        return "Leaning bot, not proven yet"
    return "Market wins: no edge"


def _row(section, detail, d, means="", calib=False):
    if not len(d):
        return None
    return {"Section": section, "Detail": detail, "Games": _games(d), "Lines": len(d), "Bot Chance %": _pct(d.p_bot.mean()),
            "Market Chance %": _pct(d.p_mkt.mean()), "Over Hit %": _pct(d.over.mean()),
            "Bot Side Hit %": None if calib else _pct(d.hit.mean()), "Break-even %": None if calib else _pct(d.price.mean()),
            "Profit per $1": None if calib else round(float(d.pnl.mean()), 3),
            "Verdict": "" if calib else _verdict(d), "What It Means": means}


def report(df: pd.DataFrame, unit="points", note=None) -> pd.DataFrame:
    """The Totals vs Market tab for one bot. `df` holds line, p_bot, actual and optionally p_mkt, group and book (True for a
    sportsbook line priced at -110, False for a Polymarket price)."""
    d = _prep(df)
    if d.empty:
        return pd.DataFrame({"Note": [note or "No graded game totals with a market line yet; this tab fills in as games finish."]})
    rows = []
    bias = float((d.actual - d.line).mean())
    sharp_bot, sharp_mkt = _loss(d.p_bot, d.over), _loss(d.p_mkt, d.over)
    who = ("the bot" if sharp_bot < sharp_mkt else "the market") if d.p_mkt.nunique() > 1 else None
    rows.append(_row("Overall", "Every graded total", d,
                     f"Finals landed {abs(bias):.1f} {unit} {'over' if bias > 0 else 'under'} the line on average. "
                     + (f"Sharper chances over every game: {who} (log loss bot {sharp_bot:.3f}, market {sharp_mkt:.3f}; lower is better)."
                        if who else f"Bot log loss {sharp_bot:.3f} vs {np.log(2):.3f} for a coin flip at the line (lower is better)."),
                     calib=True))
    rows.append(_row("Overall", "Bot's lean at any gap", d, "Back the bot's side of every line, whatever the size of the gap"))
    # calibration: bins of the bot's Over chance
    bins = [0, .35, .45, .55, .65, 1.0001]
    labels = ["Under 35%", "35-45%", "45-55%", "55-65%", "65%+"]
    d["band"] = pd.cut(d.p_bot, bins, labels=labels, right=False)
    for b in labels:
        x = d[d.band == b]
        if len(x):
            rows.append(_row("Calibration", f"Bot said Over {b}", x,
                             "Calibrated when Over Hit % sits close to Bot Chance %", calib=True))
    for t in THRESHOLDS:
        x = d[d.gap >= t]
        rows.append(_row("Disagreement", f"Bot and market {int(t * 100)}+ pts apart", x,
                         "Only the games where they disagree: this is where an edge would show") or
                    {"Section": "Disagreement", "Detail": f"Bot and market {int(t * 100)}+ pts apart", "Games": 0, "Verdict": "No games"})
    if "group" in d and d.group.notna().any():
        for g, x in d[d.gap >= THRESHOLDS[0]].groupby("group"):
            rows.append(_row("By group", f"{g} (5+ pts apart)", x))
    try:
        d["lband"] = pd.qcut(d.line, 3, labels=["Low lines", "Middle lines", "High lines"], duplicates="drop")
        for g, x in d[d.gap >= THRESHOLDS[0]].groupby("lband", observed=True):
            lo, hi = x.line.min(), x.line.max()
            rows.append(_row("By line", f"{g} ({lo:g}-{hi:g}, 5+ pts apart)", x))
    except ValueError:
        pass
    out = pd.DataFrame([r for r in rows if r]).reindex(columns=COLS)
    if note:
        out = pd.concat([out, pd.DataFrame([{"Section": "Note", "What It Means": note}])], ignore_index=True)
    return out


def report_sources(sources: dict, unit="points", note=None) -> pd.DataFrame:
    """One tab for several markets (say the Vegas total and Polymarket's lines): each gets its own full report, with the market's
    name in front of every section, so a sportsbook line and an exchange price are never mixed in one verdict."""
    parts = []
    for name, df in sources.items():
        r = report(df, unit)
        if "Section" not in r:
            r = pd.DataFrame([{"Section": name, "What It Means": r.iloc[0, 0]}])
        else:
            r["Section"] = name + " · " + r.Section
        parts.append(r)
    out = pd.concat(parts, ignore_index=True).reindex(columns=COLS) if parts else pd.DataFrame(columns=COLS)
    if note:
        out = pd.concat([out, pd.DataFrame([{"Section": "Note", "What It Means": note}])], ignore_index=True)
    return out
