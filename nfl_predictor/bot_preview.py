"""Gameday preview: the bots' best plays for the NFL games on one date (Eastern time).

Reads the bots' memory (the nfl-model-memory branch) and prints JSON rows, one per play:
  Slip      the Picker's slips for that day, with the bank money on each and its expected payout
  Pick      the strongest Suggested Picks (player props vs a line), Questionable players flagged
  Best Bet  Polymarket bets that still clear the bot's learned edge threshold at the latest price
  Game      each game's pick and win chance

    NFL_MEMORY_DIR=<dir> python bot_preview.py --memory <dir> --date 2026-11-23
(NFL_MEMORY_DIR makes the learner's thresholds come from the same memory.)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import PICKER_BANKROLL

MAX_PICKS, MAX_BETS = 6, 6
MIN_STAKE = 1.0


def preview(mem: Path, date: str) -> list[dict]:
    import bot_learner as learner
    games = pd.read_csv(mem / "latest" / "game_predictions.csv")
    games = games[pd.to_datetime(games.kickoff).dt.strftime("%Y-%m-%d") == date]
    ids = set(games.game_id)
    names = {g.game_id: f"{g.away_team} @ {g.home_team}" for g in games.itertuples()}
    kick = {g.game_id: str(g.kickoff)[11:16] for g in games.itertuples()}
    rows = []

    def add(section, game_id, play, chance=None, stake=None, payout=None, risk="", note="", game=None):
        rows.append({"id": f"{section[:4].lower()}-{len(rows) + 1}", "date": date, "section": section,
                     "game": game or names.get(game_id, ""), "kickoff_et": kick.get(game_id, ""),
                     "play": play, "chance_pct": None if chance is None else round(100 * float(chance), 1),
                     "stake_usd": None if stake is None else round(float(stake), 2),
                     "expected_payout_usd": None if payout is None else round(float(payout), 2),
                     "risk": risk, "note": note})

    # Picker slips (all Picker slips for that day, Green first)
    sl_path = mem / "picker_slips.csv.gz"
    if sl_path.exists():
        sl = pd.read_csv(sl_path)
        sl = sl[sl.status.isin(["proposed", "placed"]) & (sl.earliest_kickoff.astype(str).str[:10] == date)]
        order = {"Green": 0, "Yellow": 1, "Red": 2}
        sl = sl.assign(_o=sl.risk.map(order)).sort_values(["_o", "ev"], ascending=[True, False])
        for s in sl.itertuples():
            legs = json.loads(s.legs)
            text = "; ".join(f"{l['player']} {l['stat']} {l['pick']} {l['line']:g}" for l in legs)
            ud = f"Underdog ${s.ud_stake:.0f}" if s.ud_stake > 0 else "Underdog skipped"
            gids = sorted({l["game_id"] for l in legs}, key=lambda x: kick.get(x, ""))
            add("Slip", gids[0] if gids else "", f"{s.mode} {s.n}-pick: {text}", s.p_profit,
                s.pp_stake, s.pp_stake * s.ev, s.risk, f"PrizePicks ${s.pp_stake:.0f}; {ud}; {s.status}",
                game=None if len(gids) == 1 else f"{len(gids)} games")

    # Suggested Picks
    sp_path = mem / "suggested_picks.csv.gz"
    if sp_path.exists():
        sp = pd.read_csv(sp_path)
        sp = sp[sp.game_id.isin(ids) & (sp.result == "pending")].sort_values("lean_pct", ascending=False).head(MAX_PICKS)
        for r in sp.itertuples():
            note = "Questionable: check status before locking in" if str(r.note) == "Questionable" else ""
            src = "Polymarket line" if r.line_source == "Polymarket line" else "bot's reference line"
            add("Pick", r.game_id, f"{r.player} {r.stat} {r.pick} {r.line:g}", r.lean_pct / 100,
                note=(note + "; " if note else "") + src)

    # Best Bets still good at the latest price
    m = pd.read_csv(mem / "market_bets.csv.gz", low_memory=False)
    m = m[m.game_id.isin(ids) & m.result.isna()]
    if len(m):
        m = m[m.last_seen == m.last_seen.max()]
        edges = pd.DataFrame({"game_id": m.game_id, "type": m.type, "side": m.side, "model_prob": m.last_prob,
                              "price": m.last_price, "edge": m.last_prob - m.last_price, "liquidity": m.liquidity})
        bets = learner.best_bets(edges.dropna(subset=["price", "model_prob"]), learner.state()["decisions"])
        for b in bets.head(MAX_BETS).itertuples():
            stake = max(MIN_STAKE, round(b.stake * PICKER_BANKROLL, 2))  # never under $1
            add("Best Bet", b.game_id, f"{b.side} at {100 * b.price:.0f}¢", b.model_prob, stake,
                stake * b.model_prob / b.price, note=f"Edge {100 * b.edge:.1f} pts; ${b.liquidity:,.0f} liquidity")

    # Game picks
    for g in games.itertuples():
        home = g.home_win_prob >= 0.5
        team, prob = (g.home_team, g.home_win_prob) if home else (g.away_team, 1 - g.home_win_prob)
        add("Game", g.game_id, f"{team} to win; fair spread {g.home_team} {-g.pred_margin:+.1f}, total {g.pred_total:.1f}",
            prob, note=f"Vegas: {g.home_team} {-g.spread_line:+.1f}, total {g.total_line:.1f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", required=True)
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    print(json.dumps(preview(Path(a.memory), a.date), default=lambda x: None if x != x else x))
