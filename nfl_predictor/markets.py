"""Compare model probabilities with live Polymarket prices.

For every open NFL market with a real two-sided order book, works out the model's
probability for each side, the price to buy that side (best ask), and the edge
(model probability minus price). Edges are before Polymarket fees.
"""
import gzip
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from bot_predictor import load_residuals, over_prob
from config import POLYMARKET_MIN_LIQUIDITY, RAW

NICKNAMES = {
    "Cardinals": "ARI", "Falcons": "ATL", "Ravens": "BAL", "Bills": "BUF", "Panthers": "CAR", "Bears": "CHI",
    "Bengals": "CIN", "Browns": "CLE", "Cowboys": "DAL", "Broncos": "DEN", "Lions": "DET", "Packers": "GB",
    "Texans": "HOU", "Colts": "IND", "Jaguars": "JAX", "Chiefs": "KC", "Raiders": "LV", "Chargers": "LAC",
    "Rams": "LA", "Dolphins": "MIA", "Vikings": "MIN", "Patriots": "NE", "Saints": "NO", "Giants": "NYG",
    "Jets": "NYJ", "Eagles": "PHI", "Steelers": "PIT", "49ers": "SF", "Seahawks": "SEA", "Buccaneers": "TB",
    "Titans": "TEN", "Commanders": "WAS",
}
PROP_TYPES = {  # Polymarket sportsMarketType -> (our stat label, fixed line or None)
    "passing_yards": ("Pass Yards", None), "passing_touchdowns": ("Pass TDs", None),
    "passing_attempts": ("Pass Attempts", None), "passing_completions": ("Pass Completions", None),
    "rushing_yards": ("Rush Yards", None), "receptions": ("Receptions", None),
    "receiving_yards": ("Receiving Yards", None), "anytime_touchdowns": ("Rush+Rec TDs", 0.5),
}  # 2+ TD markets are skipped: the TD model is validated for "at least one" only
# Player props on Polymarket are thin; require a two-sided quote and a lower liquidity bar.
PROP_MIN_LIQUIDITY = 100
# Long-shot prices are where the outcome-distribution tails are least certain.
GAME_PRICE_RANGE = (0.10, 0.90)


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s).strip().replace("  ", " ")


def load_events():
    path = RAW / "polymarket.json.gz"
    if not path.exists():
        return None, []
    snap = json.load(gzip.open(path, "rt"))
    return snap["fetched_at"], snap["events"]


def quotes(m):
    """Price to buy side 1 and side 2, from the order book."""
    bid, ask = m.get("bestBid"), m.get("bestAsk")
    if bid is None or ask is None or not m.get("acceptingOrders", True) or m.get("closed"):
        return None
    return float(ask), float(1 - bid)


def polymarket_edges(games: pd.DataFrame, dists: pd.DataFrame) -> pd.DataFrame:
    fetched_at, events = load_events()
    if not events:
        return pd.DataFrame()
    by_teams = {frozenset((r.home_team, r.away_team)): r for r in games.itertuples()}
    R = load_residuals()
    props = {(norm_name(r.player), r.stat): r for r in dists.itertuples()} if len(dists) else {}
    rows = []

    def add(game, market, side, prob, price, liq, kind, extra=""):
        rows.append({"game": f"{game.away_team} @ {game.home_team}", "kickoff": game.gameday, "type": kind,
                     "market": market, "side": side, "model_prob": float(prob), "price": price,
                     "edge": float(prob) - price, "liquidity": round(liq), "note": extra, "prices_as_of": fetched_at})

    for ev in events:
        markets = ev.get("markets", [])
        ml = next((m for m in markets if m.get("sportsMarketType") == "moneyline"), None)
        teams = set()
        if ml:
            teams = {NICKNAMES.get(o) for o in json.loads(ml["outcomes"])}
        else:
            slug = ev.get("slug", "").split("-")
            if len(slug) > 3:
                teams = {slug[1].upper(), slug[2].upper()}
                teams = {"LA" if t == "LAR" else t for t in teams}
        game = by_teams.get(frozenset(teams))
        if game is None:
            continue
        mu_h = game.pred_margin
        for m in markets:
            kind, q, liq = m.get("sportsMarketType"), quotes(m), float(m.get("liquidityNum") or 0)
            if q is None:
                continue
            outcomes = json.loads(m["outcomes"])
            question = m.get("question", "")
            if kind in ("moneyline", "spreads", "totals", "team_totals"):
                if liq < POLYMARKET_MIN_LIQUIDITY:
                    continue
                if kind == "moneyline":
                    t1 = NICKNAMES.get(outcomes[0])
                    ph = float(R['margin'].prob_over(mu_h, 0))
                    p1 = ph if t1 == game.home_team else 1 - ph
                    vegas = game.vegas_home_prob if t1 == game.home_team else 1 - game.vegas_home_prob
                    note = f"Vegas no-vig {outcomes[0]} {100 * vegas:.1f}%" if pd.notna(vegas) else ""
                    add(game, question, outcomes[0], p1, q[0], liq, "Moneyline", note)
                    add(game, question, outcomes[1], 1 - p1, q[1], liq, "Moneyline", note)
                elif kind == "spreads":
                    t1 = NICKNAMES.get(re.match(r"Spread: (.+?) \(", question).group(1))
                    mu1 = mu_h if t1 == game.home_team else -mu_h
                    p1 = float(R['margin'].prob_over(mu1, -float(m["line"])))
                    add(game, question, f"{outcomes[0]} {float(m['line']):+g}", p1, q[0], liq, "Spread")
                    add(game, question, f"{outcomes[1]} {-float(m['line']):+g}", 1 - p1, q[1], liq, "Spread")
                elif kind == "totals":
                    p1 = float(R['total'].prob_over(game.pred_total, float(m["line"])))
                    add(game, question, f"Over {m['line']}", p1, q[0], liq, "Total")
                    add(game, question, f"Under {m['line']}", 1 - p1, q[1], liq, "Total")
                else:
                    team = NICKNAMES.get(question.split(" Team Total")[0])
                    mu = game.pred_home_score if team == game.home_team else game.pred_away_score
                    p1 = float(R['team'].prob_over(mu, float(m["line"])))
                    add(game, question, f"{question.split(' Team')[0]} Over {m['line']}", p1, q[0], liq, "Team Total")
                    add(game, question, f"{question.split(' Team')[0]} Under {m['line']}", 1 - p1, q[1], liq, "Team Total")
            elif kind in PROP_TYPES and liq >= PROP_MIN_LIQUIDITY:
                stat, fixed = PROP_TYPES[kind]
                name = question.split(":")[0]
                d = props.get((norm_name(name), stat))
                if d is None:
                    continue
                line = fixed if fixed is not None else float(m["line"])
                p1 = float(over_prob(d.dist, d.center, d.scale, line))
                label = {0.5: "Anytime TD", 1.5: "2+ TDs"}.get(fixed, f"{stat}")
                yes, no = ("Yes", "No") if fixed is not None else (f"Over {line}", f"Under {line}")
                note = f"proj {d.projection:.1f}" + (" · thin market" if liq < POLYMARKET_MIN_LIQUIDITY else "")
                add(game, question, f"{name} {label} {yes}", p1, q[0], liq, "Player Prop", note)
                add(game, question, f"{name} {label} {no}", 1 - p1, q[1], liq, "Player Prop", note)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    game = df.type != "Player Prop"
    lo, hi = GAME_PRICE_RANGE
    df = df[(game & df.price.between(lo, hi)) | (~game & df.price.between(0.05, 0.95))]
    return df.sort_values("edge", ascending=False).reset_index(drop=True)
