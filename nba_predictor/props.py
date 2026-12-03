"""Compare the model's projections with live Polymarket NBA player-prop prices (before fees)."""
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import MEMORY, POLYMARKET_PROPS, RAW, STATS
from sim import Chances
import core.feedback as feedback
from core.market import bet_verdict, blend, read_weight
from core.polymarket import load_snapshot, norm_name
from core.tz import tip_label


ET = ZoneInfo("America/New_York")
MIN_LIQUIDITY = 100       # thinner markets have placeholder-like prices
MAX_TRUSTED_EDGE = 8      # same lesson as the NFL bots: bigger gaps vs the market are usually model error


def polymarket_props():
    """Open player-prop markets: name, stat, line, price to buy Over (ask) and Under (1 - bid), ET game date."""
    fetched_at, events = load_snapshot(RAW / "polymarket.json.gz")  # empty if missing or older than 3 hours
    if not events:
        return pd.DataFrame(), fetched_at
    rows = []
    for ev in events:
        for m in ev.get("markets", []):
            stat = POLYMARKET_PROPS.get(m.get("sportsMarketType"))
            if not stat or m.get("closed") or not m.get("acceptingOrders", True):
                continue
            bid, ask, gs = m.get("bestBid"), m.get("bestAsk"), m.get("gameStartTime")
            if bid is None or ask is None or not gs or m.get("line") is None:
                continue
            start = datetime.fromisoformat(gs.replace(" ", "T").replace("+00", "+00:00")).astimezone(ET)
            if start <= datetime.now(timezone.utc).astimezone(ET):
                continue  # in-play prices are not pre-game prices: never show, log or learn from them
            rows.append({"name": m["question"].split(":")[0], "start_utc": start.astimezone(timezone.utc).isoformat(), "key": norm_name(m["question"].split(":")[0]),
                         "stat": stat, "line": float(m["line"]), "over_price": float(ask), "under_price": float(1 - bid),
                         "date": start.date().isoformat(), "start_ct": tip_label(start.astimezone(timezone.utc).isoformat()),
                         "liquidity": round(m["liquidityNum"]) if m.get("liquidityNum") is not None else None, "volume": m.get("volumeNum")})
    return pd.DataFrame(rows), fetched_at


def edges(proj: pd.DataFrame, dists: dict, injuries: pd.DataFrame) -> pd.DataFrame:
    pm, _ = polymarket_props()
    if pm.empty:
        return pd.DataFrame()
    proj = proj.assign(key=proj.player.map(norm_name))
    chances = Chances(proj, dists)
    w = read_weight(MEMORY / "market_weight.json")  # how far the bot's number is moved from the market's (learned)
    fb = feedback.load(MEMORY / "picker_feedback.json")  # learned: how often each stat and side has really come in vs the bot's chance
    # ESPN's schedule is the tip-off to trust: Polymarket's start time is sometimes a placeholder.
    sched = {g["game_id"]: g["start_utc"] for g in json.loads((RAW / "upcoming.json").read_text())}
    now = datetime.now(timezone.utc)
    out = []
    for r in pm.itertuples():
        hit = proj[(proj.key == r.key) & (proj.date == r.date)]
        if hit.empty:
            continue
        p = hit.iloc[0]
        tip_utc, tip_ct = r.start_utc, r.start_ct
        espn = sched.get(str(p.game_id))
        if espn:
            t = datetime.fromisoformat(espn.replace("Z", "+00:00"))
            if t <= now:
                continue  # under way by ESPN's clock
            tip_utc, tip_ct = t.isoformat(), tip_label(espn)
        disp, use_model = dists[r.stat]
        raw_over = chances.over(hit.index[0], r.stat, r.line)
        p_over = feedback.learned_over(raw_over, r.stat, fb)  # corrected by the graded record for this stat and side
        mid = (r.over_price + 1 - r.under_price) / 2  # the market's own chance of Over (bid/ask midpoint)
        for side, raw, prob, price, mkt in (("Over", raw_over, p_over, r.over_price, mid), ("Under", 1 - raw_over, 1 - p_over, r.under_price, 1 - mid)):
            adj = float(blend(prob, mkt, w))
            out.append({"Player": p.player, "Team": p.team, "Opp": p.opp, "Date": r.date, "Tip (CT)": tip_ct,
                        "Stat": STATS[r.stat], "Line": r.line, "Side": side, "Bot Chance %": round(100 * raw, 1),
                        "Learned Chance %": round(100 * prob, 1), "Adjusted Chance %": round(100 * adj, 1), "Price ¢": round(100 * price, 1),
                        "Edge (pts)": round(100 * (adj - price), 1), "Raw Edge (pts)": round(100 * (prob - price), 1),
                        "Projection": round(float(p[r.stat]), 1), "Source": dists["_methods"][r.stat] if use_model else "recent average",
                        "Liquidity $": r.liquidity, "Spread ¢": round(100 * (r.over_price + r.under_price - 1), 1),
                        "player_id": p.player_id, "tip_utc": tip_utc})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    inj = injuries.set_index("player_id").status if len(injuries) else pd.Series(dtype=str)
    df["Injury Report"] = df.player_id.map(inj).fillna("")
    df = df[~df["Injury Report"].isin(["Out"])]  # a player ruled out has no prop
    df = df[df["Price ¢"].between(5, 95) & (df["Liquidity $"].fillna(0) >= MIN_LIQUIDITY)]
    df["Note"] = np.where(df["Raw Edge (pts)"] > MAX_TRUSTED_EDGE, "Raw gap over 8 points: more often a model miss than an opportunity", "")
    df["Pays per $1"] = (100 / df["Price ¢"]).round(2)
    df["Bet?"] = bet_verdict(df["Bot Chance %"] / 100, df["Price ¢"] / 100, df["Spread ¢"] / 100, df["Adjusted Chance %"] / 100)
    # The buy price can sit well above the midpoint on a thin book: no bet unless the anchored edge at that price is positive.
    df.loc[df["Bet?"].eq("Bet") & (df["Edge (pts)"] <= 0), "Bet?"] = "No: price too far above the market midpoint"
    # In the order the games start (soonest first); within each game time, sides that pass the bet rule first, then best edge.
    df = (df.assign(_bet=df["Bet?"].eq("Bet")).sort_values(["tip_utc", "_bet", "Edge (pts)"], ascending=[True, False, False])
          .drop(columns="_bet").reset_index(drop=True))
    return df.drop(columns="player_id")


def likely_overs(df: pd.DataFrame, min_chance=60.0) -> pd.DataFrame:
    """Overs the bot expects to hit (anchored chance of at least min_chance), soonest game first. The chance is what makes an Over
    likely; "Good price?" says whether the price still leaves an edge (a likely Over is often already priced in)."""
    if df.empty:
        return pd.DataFrame({"Note": ["No live Polymarket props to rank right now."]})
    o = df[(df.Side == "Over") & (df["Adjusted Chance %"] >= min_chance)].copy()
    if o.empty:
        return pd.DataFrame({"Note": [f"No Over reaches a {min_chance:.0f}% anchored chance right now."]})
    o["Good price?"] = np.where(o["Edge (pts)"] > 0, "Yes", "Priced in")
    o["Why"] = "Projected " + o.Projection.astype(str) + " vs a line of " + o.Line.astype(str)
    o = o.sort_values(["tip_utc", "Adjusted Chance %"], ascending=[True, False])
    return o[["Player", "Team", "Opp", "Tip (CT)", "Stat", "Line", "Adjusted Chance %", "Price ¢", "Edge (pts)", "Good price?",
              "Projection", "Why", "Liquidity $", "Injury Report"]].reset_index(drop=True)
