"""A simulated single-bet account for bots without pick'em slips (college basketball, soccer).

It starts at core.slips.PICKER_BANKROLL ($10) on the same reset date as the Picker accounts, so every sport grows from the same
starting point. Each run it settles finished bets, then places the bot's Best Bets that start within the next 24 hours:
  * one bet per game, best first, as a buy of contracts at the listed price (a win pays $1 per contract)
  * stake: 5% of the balance x the risk factor (PICKER_RISK_FACTOR) x 1 - 2 by confidence (a `conf` column from the sport, 0 - 1;
    else from the edge: 2 points over the price is 0, 8 or more is 1), at most core.slips.MAX_SLIP_PCT x min(factor, 2), rounded to
    25 cents, never under $1
  * never more than core.slips.max_open() of the balance waiting on unfinished games
A sport supplies the candidate bets and a grade function; this module keeps the ledger (one row per bet) and builds the tab.
"""
import json

import numpy as np
import pandas as pd

from core.slips import CONF_MAX, MAX_SLIP_PCT, MIN_STAKE, PICKER_BANKROLL, RESET_AT, RISK_FACTOR, max_open, sized_stake

COLS = ["bet_id", "league", "game_id", "pick", "spec", "price", "chance", "stake", "tip_utc", "placed_at", "status", "payout",
        "settled_at", "result"]
STAKE_PCT = 0.05
WINDOW_H = 24
EDGE_FLOOR, EDGE_FULL = 0.02, 0.08  # edge (chance - price) that counts as no extra confidence / full confidence


def confidence(r) -> float:
    c = getattr(r, "conf", None)
    if c is not None and c == c:
        return float(np.clip(c, 0.0, 1.0))
    return float(np.clip((float(r.chance) - float(r.price) - EDGE_FLOOR) / (EDGE_FULL - EDGE_FLOOR), 0.0, 1.0))


def load(path):
    if path.exists():
        a = pd.read_csv(path, dtype={"bet_id": str, "game_id": str})
        for c in COLS:
            if c not in a:
                a[c] = np.nan
        a = a[COLS].copy()
        for c in ("league", "pick", "spec", "tip_utc", "placed_at", "status", "settled_at", "result"):
            a[c] = a[c].astype(object).where(a[c].notna(), "")  # a column with no values yet reloads as numbers
        return a
    return pd.DataFrame(columns=COLS)


def balance(acct):
    if not len(acct):
        return PICKER_BANKROLL
    return PICKER_BANKROLL - float(acct.stake.fillna(0).sum()) + float(acct.payout.fillna(0).sum())


def open_stakes(acct):
    return float(acct[acct.status == "open"].stake.fillna(0).sum()) if len(acct) else 0.0


def settle(acct, grade, stamp):
    """grade(row) -> 'WIN', 'LOSS', 'PUSH' (stake back) or None while the game is not final."""
    for i, r in acct[acct.status == "open"].iterrows():
        res = grade(r)
        if res is None:
            continue
        pay = float(r.stake) / float(r.price) if res == "WIN" else float(r.stake) if res == "PUSH" else 0.0
        acct.loc[i, ["status", "payout", "settled_at", "result"]] = ["settled", round(pay, 2), stamp, res]
    return acct


def place(acct, cands, stamp, now_utc):
    """cands: DataFrame with bet_id, league, game_id, pick, spec (dict), price (0-1), chance (0-1), tip_utc, best first."""
    if cands is None or not len(cands) or stamp < RESET_AT:
        return acct
    have, games = set(acct.bet_id.astype(str)), set(acct.game_id.astype(str))
    bank, used = balance(acct), open_stakes(acct)
    new = []
    for r in cands.itertuples(index=False):
        tip = pd.Timestamp(r.tip_utc)
        tip = tip.tz_localize("UTC") if tip.tzinfo is None else tip
        if str(r.bet_id) in have or str(r.game_id) in games or not (now_utc < tip <= now_utc + pd.Timedelta(hours=WINDOW_H)):
            continue
        if not 0.02 < float(r.price) < 0.98:
            continue
        stake = sized_stake(STAKE_PCT, bank, confidence(r))
        if stake > bank - used or used + stake > max_open() * bank:
            break
        used += stake
        games.add(str(r.game_id))
        new.append({"bet_id": str(r.bet_id), "league": r.league, "game_id": str(r.game_id), "pick": r.pick, "spec": json.dumps(r.spec),
                    "price": round(float(r.price), 4), "chance": round(float(r.chance), 4), "stake": stake, "tip_utc": str(r.tip_utc),
                    "placed_at": stamp, "status": "open", "payout": np.nan, "settled_at": "", "result": ""})
    return pd.concat([acct, pd.DataFrame(new)], ignore_index=True) if new else acct


def tab(acct, how_priced):
    """The Bet Account tab: balance and results, then every bet (newest first)."""
    bank, opn = balance(acct), open_stakes(acct)
    done = acct[acct.status == "settled"] if len(acct) else acct
    staked = float(done.stake.sum()) if len(done) else 0.0
    paid = float(done.payout.sum()) if len(done) else 0.0
    won = int((done.result == "WIN").sum()) if len(done) else 0
    lost = int((done.result == "LOSS").sum()) if len(done) else 0
    path = [PICKER_BANKROLL]
    for r in done.sort_values("settled_at").itertuples() if len(done) else []:
        path.append(path[-1] - r.stake + r.payout)
    path = np.array(path)
    rows = [
        ["Account", "Starting balance $", PICKER_BANKROLL, f"simulated; started at ${PICKER_BANKROLL:g} on {RESET_AT} UTC, like every Picker account"],
        ["", "Current balance $", round(bank, 2), "settled results plus money waiting on open bets"],
        ["", "Net profit / loss $", round(bank - PICKER_BANKROLL, 2), ""],
        ["", "Money at risk now $", round(opn, 2), f"cap: {max_open():.0%} of balance"],
        ["Results", "Settled bets", len(done), f"won {won}, lost {lost}" + (f", pushed {len(done) - won - lost}" if len(done) - won - lost else "")],
        ["", "Total staked $", round(staked, 2), ""],
        ["", "Total returned $", round(paid, 2), ""],
        ["", "ROI on settled bets", round((paid - staked) / staked, 3) if staked else None, "profit divided by money staked"],
        ["", "Chance the bot gave vs hit rate", f"{100 * done.chance.mean():.1f}% said, {100 * won / max(won + lost, 1):.1f}% won" if won + lost else "",
         "a hit rate above what it said means the chances were too cautious"],
        ["", "Largest drop from a peak $", round(float((np.maximum.accumulate(path) - path).max()), 2), ""],
        ["Rules", "How bets are chosen", "", f"the Best Bets that start within {WINDOW_H} hours, one per game, best first; "
         f"{STAKE_PCT * RISK_FACTOR:.0%} of the balance x 1 - {CONF_MAX:g} by the bot's confidence, at most "
         f"{MAX_SLIP_PCT * min(RISK_FACTOR, 2.0):.0%} (risk factor {RISK_FACTOR:g}; in 25¢ steps, never under ${MIN_STAKE:g}); {how_priced}"],
    ]
    out = pd.DataFrame(rows, columns=["Section", "Item", "Value", "Detail"])
    if len(acct):
        b = acct.sort_values("placed_at", ascending=False).head(150)
        bets = pd.DataFrame({"Section": "Bet", "Item": b.pick + " (" + b.league + ")", "Value": b.stake,
                             "Detail": [f"placed {p} at {100 * pr:.0f}¢, bot {100 * c:.0f}%; " +
                                        (f"{res}: returned ${pay:.2f}" if s == "settled" else f"open, starts {t[:16].replace('T', ' ')} UTC")
                                        for p, pr, c, s, res, pay, t in zip(b.placed_at, b.price, b.chance, b.status, b.result, b.payout,
                                                                            b.tip_utc.astype(str))]})
        out = pd.concat([out, bets], ignore_index=True)
    return out
