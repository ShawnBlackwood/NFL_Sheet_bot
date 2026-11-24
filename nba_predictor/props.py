"""Compare the model's projections with live Polymarket NBA player-prop prices (before fees)."""
import gzip
import json
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import POLYMARKET_PROPS, RAW, STATS
from distributions import over_prob

ET = ZoneInfo("America/New_York")
MAX_PRICE_AGE_HOURS = 3
MIN_LIQUIDITY = 100       # thinner markets have placeholder-like prices
MAX_TRUSTED_EDGE = 8      # same lesson as the NFL bots: bigger gaps vs the market are usually model error


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s).strip().replace("  ", " ")


def polymarket_props():
    """Open player-prop markets: name, stat, line, price to buy Over (ask) and Under (1 - bid), ET game date."""
    path = RAW / "polymarket.json.gz"
    if not path.exists():
        return pd.DataFrame(), None
    snap = json.load(gzip.open(path, "rt"))
    age = (datetime.now(ET) - datetime.fromisoformat(snap["fetched_at"])).total_seconds() / 3600
    if age > MAX_PRICE_AGE_HOURS:
        print(f"Props: Polymarket snapshot is {age:.1f} hours old; ignoring its prices")
        return pd.DataFrame(), snap["fetched_at"]
    rows = []
    for ev in snap["events"]:
        for m in ev.get("markets", []):
            stat = POLYMARKET_PROPS.get(m.get("sportsMarketType"))
            if not stat or m.get("closed") or not m.get("acceptingOrders", True):
                continue
            bid, ask, gs = m.get("bestBid"), m.get("bestAsk"), m.get("gameStartTime")
            if bid is None or ask is None or not gs or m.get("line") is None:
                continue
            start = datetime.fromisoformat(gs.replace(" ", "T").replace("+00", "+00:00")).astimezone(ET)
            rows.append({"name": m["question"].split(":")[0], "key": norm_name(m["question"].split(":")[0]),
                         "stat": stat, "line": float(m["line"]), "over_price": float(ask), "under_price": float(1 - bid),
                         "date": start.date().isoformat(), "start_et": start.strftime("%a %-I:%M %p"),
                         "liquidity": round(m["liquidityNum"]) if m.get("liquidityNum") is not None else None, "volume": m.get("volumeNum")})
    return pd.DataFrame(rows), snap["fetched_at"]


def edges(proj: pd.DataFrame, dists: dict, injuries: pd.DataFrame) -> pd.DataFrame:
    pm, _ = polymarket_props()
    if pm.empty:
        return pd.DataFrame()
    proj = proj.assign(key=proj.player.map(norm_name))
    out = []
    for r in pm.itertuples():
        hit = proj[(proj.key == r.key) & (proj.date == r.date)]
        if hit.empty:
            continue
        p = hit.iloc[0]
        disp, use_model = dists[r.stat]
        p_over = float(over_prob(p[f"{r.stat}_dist"], p[f"{r.stat}_center"], p[f"{r.stat}_scale"], r.line))
        for side, prob, price in (("Over", p_over, r.over_price), ("Under", 1 - p_over, r.under_price)):
            out.append({"Player": p.player, "Team": p.team, "Opp": p.opp, "Date": r.date, "Tip (ET)": r.start_et,
                        "Stat": STATS[r.stat], "Line": r.line, "Side": side, "Bot Chance %": round(100 * prob, 1),
                        "Price ¢": round(100 * price, 1), "Edge (pts)": round(100 * (prob - price), 1),
                        "Projection": round(float(p[r.stat]), 1), "Source": "model" if use_model else "recent average",
                        "Liquidity $": r.liquidity, "player_id": p.player_id})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    inj = injuries.set_index("player_id").status if len(injuries) else pd.Series(dtype=str)
    df["Injury Report"] = df.player_id.map(inj).fillna("")
    df = df[~df["Injury Report"].isin(["Out"])]  # a player ruled out has no prop
    df = df[df["Price ¢"].between(5, 95) & (df["Liquidity $"].fillna(0) >= MIN_LIQUIDITY)]
    df["Note"] = np.where(df["Edge (pts)"] > MAX_TRUSTED_EDGE, "Edge over 8 points: more often a model miss than an opportunity", "")
    return df.sort_values("Edge (pts)", ascending=False).reset_index(drop=True).drop(columns="player_id")
