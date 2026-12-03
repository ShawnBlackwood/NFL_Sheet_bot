"""Polymarket NHL: moneylines and totals compared with the team model (before fees)."""
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from config import MEMORY, RAW
from core import calibrate
from core.market import bet_verdict, blend, read_weight
from core.polymarket import load_snapshot
from core.tz import CT

from games import total_over

ET = ZoneInfo("America/New_York")
MIN_LIQUIDITY = 100
MAX_TRUSTED_EDGE = 8


def edges(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per priced side: moneyline for each team, and Over/Under for each listed total."""
    fetched, events = load_snapshot(RAW / "polymarket.json.gz")
    if not events or pred.empty:
        return pd.DataFrame()
    up = json.loads((RAW / "upcoming.json").read_text())
    names = {g["game_id"]: {v["name"]: k for k, v in g["teams"].items()} for g in up}
    sched = {g["game_id"]: g.get("start_utc") for g in up}  # the league's schedule time
    pred = pred.assign(game_id=pred.game_id.astype(str))
    by_pair = {(r.date, frozenset(names[r.game_id])): r for r in pred.itertuples() if r.game_id in names}
    rows = []
    w = read_weight(MEMORY / "market_weight.json")  # how far the bot's number is moved from the market's (learned)
    cal = calibrate.load(MEMORY / "calibration.json")  # learned from graded games: how far to trust the bot's goal totals (live.learn)
    for ev in events:
        ml = next((m for m in ev.get("markets", []) if m.get("sportsMarketType") == "moneyline"), None)
        if ml is None or not ml.get("gameStartTime"):
            continue
        teams = json.loads(ml["outcomes"]) if isinstance(ml.get("outcomes"), str) else ml["outcomes"]
        start = datetime.fromisoformat(ml["gameStartTime"].replace(" ", "T").replace("+00", "+00:00")).astimezone(ET)
        g = by_pair.get((start.date().isoformat(), frozenset(teams)))
        if g is not None and sched.get(g.game_id):
            # Polymarket's start time is sometimes a placeholder; the league's schedule is the puck drop to trust.
            start = datetime.fromisoformat(sched[g.game_id].replace("Z", "+00:00")).astimezone(ET)
        if g is None or start <= datetime.now(timezone.utc).astimezone(ET):
            continue  # unknown game, or under way: in-play prices are never logged, shown or learned from
        home_name = next(n for n, a in names[g.game_id].items() if a == g.home)
        for m in ev.get("markets", []):
            typ = m.get("sportsMarketType")
            bid, ask = m.get("bestBid"), m.get("bestAsk")
            if typ not in ("moneyline", "totals") or m.get("closed") or not m.get("acceptingOrders", True) \
                    or bid is None or ask is None:
                continue
            outs = json.loads(m["outcomes"]) if isinstance(m.get("outcomes"), str) else m.get("outcomes")
            liq = m.get("liquidityNum")
            mid = (float(ask) + float(bid)) / 2  # the market's own chance for the first outcome (bid/ask midpoint)
            if typ == "moneyline":
                p0 = g.p_home if outs[0] == home_name else 1 - g.p_home
                sides = [(f"Moneyline: {outs[0]}", p0, float(ask), mid), (f"Moneyline: {outs[1]}", 1 - p0, float(1 - bid), 1 - mid)]
            else:
                line = float(m["line"])
                po = calibrate.apply(float(total_over(g.lam_home, g.lam_away, line)), cal, "total goals")
                sides = [(f"Total {line:g}: Over", po, float(ask), mid), (f"Total {line:g}: Under", 1 - po, float(1 - bid), 1 - mid)]
            for label, prob, price, mkt in sides:
                adj = float(blend(prob, mkt, w))
                rows.append({"Game": f"{g.away} @ {g.home}", "Tip (CT)": start.astimezone(CT).strftime("%a %-I:%M %p"), "Market": label,
                             "Bot Chance %": round(100 * prob, 1), "Adjusted Chance %": round(100 * adj, 1),
                             "Price ¢": round(100 * price, 1), "Edge (pts)": round(100 * (adj - price), 1),
                             "Raw Edge (pts)": round(100 * (prob - price), 1), "Liquidity $": round(liq) if liq else None,
                             "game_id": g.game_id, "Market %": round(100 * mkt, 2), "tip_utc": start.astimezone(timezone.utc).isoformat()})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["Price ¢"].between(5, 95) & (df["Liquidity $"].fillna(0) >= MIN_LIQUIDITY)]
    df["Note"] = ["Raw gap over 8 points: more often a model miss than an opportunity" if e > MAX_TRUSTED_EDGE else ""
                  for e in df["Raw Edge (pts)"]]
    df["Spread ¢"] = (2 * (df["Price ¢"] - df["Market %"])).round(1)  # buy price minus sell price (the midpoint is halfway)
    df["Pays per $1"] = (100 / df["Price ¢"]).round(2)
    df["Bet?"] = bet_verdict(df["Bot Chance %"] / 100, df["Price ¢"] / 100, df["Spread ¢"] / 100, df["Adjusted Chance %"] / 100)
    # The buy price can sit well above the midpoint on a thin book: no bet unless the anchored edge at that price is positive.
    df.loc[df["Bet?"].eq("Bet") & (df["Edge (pts)"] <= 0), "Bet?"] = "No: price too far above the market midpoint"
    # In the order the games start (soonest first); within each game time, sides that pass the bet rule first, then best edge.
    return (df.assign(_bet=df["Bet?"].eq("Bet")).sort_values(["tip_utc", "_bet", "Edge (pts)"], ascending=[True, False, False])
            .drop(columns="_bet").reset_index(drop=True))
