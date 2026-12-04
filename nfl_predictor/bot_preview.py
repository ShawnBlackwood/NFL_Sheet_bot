"""Gameday preview: the bots' best plays for the next NFL gameday (Eastern time).

Shown in the sheet's Best Bets tab (gameday_tab), which both the main bot and the Picker rewrite
on every run, so it always covers the next gameday's games that haven't kicked off yet.
Reads the bots' memory (the nfl-model-memory branch); one row per play:
  Slip      the Picker's slips for that day, with the bank money on each and its expected payout
  Pick      the strongest Suggested Picks (player props vs a line), Questionable players flagged
  Best Bet  Polymarket bets that still clear the bot's learned edge threshold at the latest price
            (in the sheet: for every upcoming game this week, not only the next gameday)
  Game      each game's pick and win chance

    NFL_MEMORY_DIR=<dir> python bot_preview.py --memory <dir> [--date 2026-11-23]
(NFL_MEMORY_DIR makes the learner's thresholds come from the same memory.)
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
CT = ZoneInfo("America/Chicago")


import pandas as pd

from config import PICKER_BANKROLL

MAX_PICKS, MAX_BETS, MAX_BETS_WEEK = 6, 6, 12
MIN_STAKE = 1.0
ET = ZoneInfo("America/New_York")


def upcoming_games(mem: Path) -> pd.DataFrame:
    """This week's predicted games that haven't kicked off yet."""
    path = mem / "latest" / "game_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    g = pd.read_csv(path)
    now = datetime.now(ET).replace(tzinfo=None)
    return g[pd.to_datetime(g.kickoff) > now]


def next_gameday(mem: Path):
    g = upcoming_games(mem)
    return None if g.empty else pd.to_datetime(g.kickoff).min().strftime("%Y-%m-%d")


def kick_label(k) -> str:
    """A stored kickoff (naive Eastern) shown in Central time, as the sheet shows every time."""
    return pd.to_datetime(k).tz_localize(ET).tz_convert(CT).strftime("%a %b %-d, %-I:%M %p")


def preview(mem: Path, date: str, all_bets: bool = False) -> list[dict]:
    """Plays for one gameday. all_bets=True lists Best Bets for every upcoming game this week."""
    import bot_learner as learner
    upcoming = upcoming_games(mem)
    if upcoming.empty:
        return []
    games = upcoming[pd.to_datetime(upcoming.kickoff).dt.strftime("%Y-%m-%d") == date]
    ids = set(games.game_id)
    names = {g.game_id: f"{g.away_team} @ {g.home_team}" for g in upcoming.itertuples()}
    kick = {g.game_id: str(g.kickoff)[11:16] for g in upcoming.itertuples()}
    when = {g.game_id: str(g.kickoff) for g in upcoming.itertuples()}
    rows = []

    def add(section, game_id, play, chance=None, stake=None, payout=None, risk="", note="", game=None):
        rows.append({"id": f"{section[:4].lower()}-{len(rows) + 1}", "date": date, "section": section,
                     "game": game or names.get(game_id, ""), "kickoff_et": kick.get(game_id, ""),
                     "kickoff": when.get(game_id, ""),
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
    bet_ids = set(upcoming.game_id) if all_bets else ids
    m = m[m.game_id.isin(bet_ids) & m.result.isna()]
    if len(m):
        m = m[m.last_seen == m.last_seen.max()]
        edges = pd.DataFrame({"game_id": m.game_id, "type": m.type, "side": m.side, "model_prob": m.last_prob,
                              "price": m.last_price, "edge": m.last_prob - m.last_price, "liquidity": m.liquidity})
        bets = learner.best_bets(edges.dropna(subset=["price", "model_prob"]), learner.state()["decisions"])
        bets = bets.head(MAX_BETS_WEEK if all_bets else MAX_BETS)
        if len(bets):  # an empty result has no columns to sort on
            bets = bets.assign(_k=bets.game_id.map(when)).sort_values(["_k", "stake"], ascending=[True, False])
        for b in bets.itertuples():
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


TAB_COLS = ["Section", "Risk", "Play", "Game", "Kickoff (CT)", "Chance %", "Stake $", "Expected Payout $", "Note"]


def gameday_tab(mem: Path) -> pd.DataFrame:
    """The sheet's Best Bets tab: the next gameday's plays plus this week's Polymarket Best Bets."""
    day = next_gameday(mem)
    if day is None:
        return pd.DataFrame({"Note": ["No upcoming games in this week's predictions yet. The tab fills in once the "
                                      "bots have projected the next games."]})
    rows = preview(mem, day, all_bets=True)
    if not rows:
        return pd.DataFrame({"Note": [f"No plays yet for {day}."]})
    d = pd.DataFrame(rows)
    labels = {"Slip": "Picker slip", "Pick": "Suggested Pick", "Best Bet": "Polymarket Best Bet", "Game": "Game pick"}
    t = pd.DataFrame({
        "Section": d.section.map(labels), "Risk": d.risk.fillna(""),
        "Play": [p.replace(": ", ":\n", 1).replace("; ", "\n") if sec == "Slip" else p for p, sec in zip(d.play, d.section)],
        "Game": d.game,
        "Kickoff (CT)": [kick_label(k) if k else "" for k in d.kickoff],
        "Chance %": d.chance_pct, "Stake $": d.stake_usd, "Expected Payout $": d.expected_payout_usd,
        "Note": d.note.fillna(""),
    })[TAB_COLS]
    return pd.concat([t, paused_row(mem, d)], ignore_index=True)


def paused_row(mem: Path, d: pd.DataFrame) -> pd.DataFrame:
    """When the bet rule has paused Polymarket betting (its own graded bets clearly lost), say so in the tab rather than
    leaving the Polymarket section silently empty."""
    try:
        import core.market as cm
        cm.load_rule(Path(mem) / "bet_rule.json")
        if not cm.PAUSED or (d.section == "Best Bet").any():
            return pd.DataFrame(columns=TAB_COLS)
        note = cm.rule_note()
    except Exception:  # noqa: BLE001 - the note is extra; never break the tab over it
        return pd.DataFrame(columns=TAB_COLS)
    return pd.DataFrame([{c: "" for c in TAB_COLS} | {"Section": "Polymarket Best Bet", "Play": "None: betting paused", "Note": note}])[TAB_COLS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", required=True)
    ap.add_argument("--date", default="", help="blank = the next gameday")
    a = ap.parse_args()
    date = a.date or next_gameday(Path(a.memory))
    print(json.dumps(preview(Path(a.memory), date) if date else [], default=lambda x: None if x != x else x))
