"""Bot report card: how the bots did on the games played in a date window.

Reads only the bots' memory (the nfl-model-memory branch) plus the schedule, and prints one
JSON row with the headline numbers. Market comparisons use pre-game prices only.

    python bot_report.py --memory <dir> --start 2026-11-19 --end 2026-11-19 --label "TNF, Week 11"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import PICKER_BANKROLL, PROCESSED
from publisher import quantile

PLATFORMS = ("PrizePicks", "Underdog", "Polymarket")


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def report(mem: Path, start: str, end: str, label: str) -> dict:
    games = pd.read_csv(PROCESSED / "games.csv")
    games["day"] = pd.to_datetime(games.kickoff).dt.strftime("%Y-%m-%d")
    win = games[(games.day >= start) & (games.day <= end)]
    ids = set(win.game_id)
    ko_utc = (pd.to_datetime(games.set_index("game_id").kickoff).dt.tz_localize("America/New_York")
              .dt.tz_convert("UTC").dt.tz_localize(None))
    out = {"report": label, "start": start, "end": end}

    # Games
    g = pd.read_csv(mem / "game_predictions.csv.gz")
    g = g[g.game_id.isin(ids) & g.actual_margin.notna()]
    out["games"] = len(g)
    if len(g):
        won = (g.actual_margin > 0).astype(float)
        vegas_pick_right = np.sign(g.vegas_home_prob - 0.5) == np.sign(g.actual_margin)
        out.update(winners_right=int((np.sign(g.home_win_prob - 0.5) == np.sign(g.actual_margin)).sum()),
                   vegas_winners_right=int(vegas_pick_right.sum()),
                   brier_bot=r(((g.home_win_prob - won) ** 2).mean()),
                   brier_vegas=r(((g.vegas_home_prob - won) ** 2).mean()),
                   margin_err_bot=r((g.pred_margin - g.actual_margin).abs().mean(), 1),
                   margin_err_vegas=r((g.vegas_spread - g.actual_margin).abs().mean(), 1),
                   total_err_bot=r((g.pred_total - g.actual_total).abs().mean(), 1),
                   total_err_vegas=r((g.vegas_total - g.actual_total).abs().mean(), 1),
                   scores="; ".join(f"{a} @ {h} {int(t / 2 - m / 2)}-{int(t / 2 + m / 2)}" for a, h, m, t in
                                    zip(g.away, g.home, g.actual_margin, g.actual_total)))

    # Player props
    p = pd.read_csv(mem / "prop_predictions.csv.gz", low_memory=False)
    p = p[p.game_id.isin(ids)]
    q = p[p.actual.notna()]
    out["props_voided"] = int((p.status == "void (did not play)").sum())
    out["props_graded"] = len(q)
    if len(q):
        lo = np.array([float(quantile(d, c, s, -1.2816)) for d, c, s in zip(q.dist, q.center, q.scale)])
        hi = np.array([float(quantile(d, c, s, 1.2816)) for d, c, s in zip(q.dist, q.center, q.scale)])
        med = np.array([float(quantile(d, c, s, 0)) for d, c, s in zip(q.dist, q.center, q.scale)])
        out.update(props_in_range=r(((q.actual >= lo) & (q.actual <= hi)).mean()),
                   props_above_middle=r((q.actual > med).mean()))

    # Polymarket, pre-game prices only
    m = pd.read_csv(mem / "market_bets.csv.gz", low_memory=False)
    m = m[m.game_id.isin(ids) & m.result.notna()]
    m = m[pd.to_datetime(m.first_seen) < m.game_id.map(ko_utc)]
    out["markets"] = len(m)
    if len(m):
        out.update(brier_markets_bot=r(((m.entry_prob - m.result) ** 2).mean(), 4),
                   brier_markets_price=r(((m.entry_price - m.result) ** 2).mean(), 4))
        b = m[m.rec_stake.notna()]
        pnl = b.rec_stake * (b.result / b.rec_price - 1) * PICKER_BANKROLL
        out.update(best_bets=len(b), best_bets_won=int(b.result.sum()), best_bets_dollars=r(pnl.sum(), 2))

    # Suggested picks
    sp = pd.read_csv(mem / "suggested_picks.csv.gz") if (mem / "suggested_picks.csv.gz").exists() else pd.DataFrame()
    sp = sp[sp.game_id.isin(ids) & sp.result.isin(["HIT", "MISS"])] if len(sp) else sp
    out.update(picks=len(sp), picks_hit=int((sp.result == "HIT").sum()) if len(sp) else 0)

    # Picker accounts (balances as of now)
    led = pd.read_csv(mem / "picker_ledger.csv.gz") if (mem / "picker_ledger.csv.gz").exists() else pd.DataFrame()
    sl = pd.read_csv(mem / "picker_slips.csv.gz") if (mem / "picker_slips.csv.gz").exists() else pd.DataFrame()
    for plat, key in zip(PLATFORMS, ("pp", "ud", "pm")):
        amt = led[led.platform == plat].amount.sum() if len(led) else 0.0
        out[f"bank_{key}"] = r(PICKER_BANKROLL + amt, 2)
    done = sl[(sl.status == "settled") & sl.earliest_kickoff.astype(str).str[:10].between(start, end)] if len(sl) else sl
    out.update(slips_settled=len(done),
               slips_won=int((done.pp_payout > done.pp_stake).sum()) if len(done) else 0)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    print(json.dumps(report(Path(a.memory), a.start, a.end, a.label)))
