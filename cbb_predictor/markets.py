"""Polymarket college basketball: moneylines, spreads and totals (full game only) priced against the team model, anchored to the market."""
import json
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from scipy.stats import norm

from config import LEAGUES, MEMORY, RAW
from core.market import bet_ok, bet_verdict, blend, read_weight
from core.polymarket import load_snapshot, norm_name
from core.tz import CT


ET = ZoneInfo("America/New_York")
MIN_LIQUIDITY = 100
KEEP_PER_GAME = 3  # best few spread lines and total lines per game (Polymarket lists about twenty of each)


def tokens(name):
    return {t for t in re.split(r"\W+", norm_name(name)) if t}


def overlap(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / max(len(ta | tb), 1)


def edges(league, full: pd.DataFrame) -> pd.DataFrame:
    """full: the Full Game rows of model.project. One row per priced side."""
    fetched, events = load_snapshot(RAW / f"polymarket_{league}.json.gz")
    if not events or full.empty:
        return pd.DataFrame()
    # how far to trust the bot over the market price, learned separately for each kind of market from graded games (live.py);
    # spreads and totals fall back to the moneyline weight until they have their own history
    w_ml = read_weight(MEMORY / "market_weight.json")
    w_by = {"moneyline": w_ml, "spreads": read_weight(MEMORY / "market_weight_spread.json", w_ml),
            "totals": read_weight(MEMORY / "market_weight_total.json", w_ml)}
    games = list(full.itertuples())
    now = datetime.now(timezone.utc)
    rows = []
    for ev in events:
        ml = next((m for m in ev.get("markets", []) if m.get("sportsMarketType") == "moneyline"), None)
        if ml is None or not ml.get("gameStartTime"):
            continue
        start = datetime.fromisoformat(ml["gameStartTime"].replace(" ", "T").replace("+00", "+00:00"))
        if start <= now:
            continue  # under way: in-play prices are never shown, logged or learned from
        teams = json.loads(ml["outcomes"]) if isinstance(ml.get("outcomes"), str) else ml["outcomes"]
        day = start.astimezone(ET).date().isoformat()
        best = max(((overlap(teams[0], g.home) + overlap(teams[1], g.away), overlap(teams[0], g.away) + overlap(teams[1], g.home), g)
                    for g in games if g.date == day), key=lambda x: max(x[0], x[1]), default=None)
        if best is None or max(best[0], best[1]) < 0.9:
            continue
        g = best[2]
        # Polymarket sometimes lists a placeholder start (often midnight ET); ESPN's schedule is the tip time to trust.
        espn = pd.to_datetime(getattr(g, "start_utc", None), utc=True, errors="coerce")
        if not pd.isna(espn):
            start = espn.to_pydatetime()
            if start <= now:
                continue  # under way by ESPN's clock
        first_is_home = best[0] >= best[1]
        # margin and win chance for the first-listed team
        m_first = g.margin if first_is_home else -g.margin
        per_game = {}
        for m in ev.get("markets", []):
            typ, bid, ask = m.get("sportsMarketType"), m.get("bestBid"), m.get("bestAsk")
            if typ not in ("moneyline", "spreads", "totals") or m.get("closed") or not m.get("acceptingOrders", True) or bid is None or ask is None:
                continue
            outs = json.loads(m["outcomes"]) if isinstance(m.get("outcomes"), str) else m["outcomes"]
            mid, liq = (float(ask) + float(bid)) / 2, m.get("liquidityNum") or 0
            if typ == "moneyline":
                p0 = float(norm.cdf(m_first / g.sd_margin))
                sides = [(f"Moneyline: {outs[0]}", p0, float(ask), mid), (f"Moneyline: {outs[1]}", 1 - p0, float(1 - bid), 1 - mid)]
            elif typ == "spreads":
                line = float(m["line"])  # the handicap for this market's first-listed team
                # The spread market can list the teams in a different order from the moneyline (favourite first): take the
                # margin for its own first team. Using the moneyline's order flipped the sign and logged 0% chances on favourites
                # (Dec 5, 2026 audit: 169 sides at 0-20% covered 51% of the time).
                sp_home = overlap(outs[0], g.home) >= overlap(outs[0], g.away)
                m_sp = g.margin if sp_home else -g.margin
                p0 = float(norm.cdf((m_sp + line) / g.sd_margin))
                sides = [(f"Spread: {outs[0]} {line:+g}", p0, float(ask), mid), (f"Spread: {outs[1]} {-line:+g}", 1 - p0, float(1 - bid), 1 - mid)]
            else:
                line = float(m["line"])
                p0 = float(1 - norm.cdf((line - g.total) / g.sd_total))
                sides = [(f"Total {line:g}: Over", p0, float(ask), mid), (f"Total {line:g}: Under", 1 - p0, float(1 - bid), 1 - mid)]
            for label, prob, price, mkt in sides:
                adj = float(blend(prob, mkt, w_by[typ]))
                per_game.setdefault(typ, []).append({
                    "Game": f"{g.away} at {g.home}", "Tip (CT)": start.astimezone(CT).strftime("%a %-I:%M %p"), "Market": label,
                    "Bot Chance %": round(100 * prob, 1), "Adjusted Chance %": round(100 * adj, 1), "Price ¢": round(100 * price, 1),
                    "Edge (pts)": round(100 * (adj - price), 1), "Raw Edge (pts)": round(100 * (prob - price), 1),
                    "Liquidity $": round(liq), "game_id": g.game_id, "Market %": round(100 * mkt, 2), "tip_utc": start.isoformat(),
                    "_type": typ})
        for typ, lst in per_game.items():
            ok = [r for r in lst if 5 <= r["Price ¢"] <= 95 and r["Liquidity $"] >= MIN_LIQUIDITY]
            ok.sort(key=lambda r: (not bool(bet_ok(r["Bot Chance %"] / 100, r["Price ¢"] / 100, 2 * (r["Price ¢"] - r["Market %"]) / 100, r["Adjusted Chance %"] / 100)),
                                   -r["Edge (pts)"]))  # bet-rule lines first
            rows += ok if typ == "moneyline" else ok[:KEEP_PER_GAME]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Note"] = ["Raw gap over 8 points: more often a model miss than an opportunity" if e > 8 else "" for e in df["Raw Edge (pts)"]]
    df.insert(0, "League", LEAGUES[league]["label"])
    df["Spread ¢"] = (2 * (df["Price ¢"] - df["Market %"])).round(1)  # buy price minus sell price (the midpoint is halfway)
    df["Pays per $1"] = (100 / df["Price ¢"]).round(2)
    df["Bet?"] = bet_verdict(df["Bot Chance %"] / 100, df["Price ¢"] / 100, df["Spread ¢"] / 100, df["Adjusted Chance %"] / 100)
    # The buy price can sit well above the midpoint on a thin book: no bet unless the anchored edge at that price is positive.
    df.loc[df["Bet?"].eq("Bet") & (df["Edge (pts)"] <= 0), "Bet?"] = "No: price too far above the market midpoint"
    # In the order the games start (soonest first); within each game time, sides that pass the bet rule first, then best edge.
    return (df.assign(_bet=df["Bet?"].eq("Bet")).sort_values(["tip_utc", "_bet", "Edge (pts)"], ascending=[True, False, False])
            .drop(columns="_bet").reset_index(drop=True))
