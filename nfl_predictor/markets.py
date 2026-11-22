"""Compare model probabilities with live Polymarket prices.

For every open NFL market with a real two-sided order book, works out the model's
probability for each side, the price to buy that side (best ask), and the edge
(model probability minus price). Edges are before Polymarket fees.
"""
import gzip
import json
import re
import unicodedata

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


MAX_PRICE_AGE_HOURS = 3  # older snapshots are ignored: their prices are no longer real


def load_events():
    """(fetched_at, events) from the latest Polymarket snapshot, or (None, []) if it is missing or stale."""
    from datetime import datetime, timezone
    path = RAW / "polymarket.json.gz"
    if not path.exists():
        return None, []
    snap = json.load(gzip.open(path, "rt"))
    age = datetime.now(timezone.utc) - datetime.fromisoformat(snap["fetched_at"])
    if age.total_seconds() > MAX_PRICE_AGE_HOURS * 3600:
        print(f"Markets: Polymarket snapshot is {age.total_seconds() / 3600:.1f} hours old; ignoring its prices")
        return snap["fetched_at"], []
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
    # Only games not yet started: once a game kicks off, Polymarket trades on the live score,
    # which a pre-game model cannot be compared with (and must never be graded or learned from).
    if "kickoff" in games:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
        games = games[pd.to_datetime(games.kickoff) > now_et]
    by_teams = {frozenset((r.home_team, r.away_team)): r for r in games.itertuples()}
    R = load_residuals()
    props = {(norm_name(r.player), r.stat): r for r in dists.itertuples()} if len(dists) else {}
    rows = []

    def add(game, market, side, prob, price, liq, kind, extra="", settle=None, mid=None, outcome=0):
        """settle describes how the bet is graded: s_type margin|total|team_score|player,
        s_team, s_line, s_dir (+1 over/yes, -1 under/no), s_player, s_stat."""
        rows.append({"game": f"{game.away_team} @ {game.home_team}", "game_id": game.game_id, "kickoff": game.gameday,
                     "type": kind, "market": market, "side": side, "model_prob": float(prob), "price": price,
                     "edge": float(prob) - price, "liquidity": round(liq), "note": extra, "prices_as_of": fetched_at,
                     "market_id": str(mid), "outcome": outcome, **(settle or {})})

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
            mid = m.get("id") or m.get("conditionId")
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
                    t2 = NICKNAMES.get(outcomes[1])
                    add(game, question, outcomes[0], p1, q[0], liq, "Moneyline", note,
                        {"s_type": "margin", "s_team": t1, "s_line": 0.0}, mid, 0)
                    add(game, question, outcomes[1], 1 - p1, q[1], liq, "Moneyline", note,
                        {"s_type": "margin", "s_team": t2, "s_line": 0.0}, mid, 1)
                elif kind == "spreads":
                    t1 = NICKNAMES.get(re.match(r"Spread: (.+?) \(", question).group(1))
                    mu1 = mu_h if t1 == game.home_team else -mu_h
                    p1 = float(R['margin'].prob_over(mu1, -float(m["line"])))
                    t2 = game.away_team if t1 == game.home_team else game.home_team
                    add(game, question, f"{outcomes[0]} {float(m['line']):+g}", p1, q[0], liq, "Spread", "",
                        {"s_type": "margin", "s_team": t1, "s_line": float(m["line"])}, mid, 0)
                    add(game, question, f"{outcomes[1]} {-float(m['line']):+g}", 1 - p1, q[1], liq, "Spread", "",
                        {"s_type": "margin", "s_team": t2, "s_line": -float(m["line"])}, mid, 1)
                elif kind == "totals":
                    p1 = float(R['total'].prob_over(game.pred_total, float(m["line"])))
                    add(game, question, f"Over {m['line']}", p1, q[0], liq, "Total", "",
                        {"s_type": "total", "s_line": float(m["line"]), "s_dir": 1}, mid, 0)
                    add(game, question, f"Under {m['line']}", 1 - p1, q[1], liq, "Total", "",
                        {"s_type": "total", "s_line": float(m["line"]), "s_dir": -1}, mid, 1)
                else:
                    team = NICKNAMES.get(question.split(" Team Total")[0])
                    mu = game.pred_home_score if team == game.home_team else game.pred_away_score
                    p1 = float(R['team'].prob_over(mu, float(m["line"])))
                    st = {"s_type": "team_score", "s_team": team, "s_line": float(m["line"])}
                    add(game, question, f"{question.split(' Team')[0]} Over {m['line']}", p1, q[0], liq, "Team Total", "",
                        {**st, "s_dir": 1}, mid, 0)
                    add(game, question, f"{question.split(' Team')[0]} Under {m['line']}", 1 - p1, q[1], liq, "Team Total", "",
                        {**st, "s_dir": -1}, mid, 1)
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
                st = {"s_type": "player", "s_player": d.player_id, "s_stat": stat, "s_line": line}
                add(game, question, f"{name} {label} {yes}", p1, q[0], liq, "Player Prop", note, {**st, "s_dir": 1}, mid, 0)
                add(game, question, f"{name} {label} {no}", 1 - p1, q[1], liq, "Player Prop", note, {**st, "s_dir": -1}, mid, 1)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    game = df.type != "Player Prop"
    lo, hi = GAME_PRICE_RANGE
    df = df[(game & df.price.between(lo, hi)) | (~game & df.price.between(0.05, 0.95))]
    from bot_learner import MAX_TRUSTED_EDGE
    big = df.edge > MAX_TRUSTED_EDGE
    df.loc[big, "note"] = (df.loc[big, "note"].fillna("") + " · edge too large to trust: likely model error").str.lstrip(" ·")
    return df.sort_values("edge", ascending=False).reset_index(drop=True)
