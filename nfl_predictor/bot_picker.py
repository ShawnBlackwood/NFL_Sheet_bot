"""Bot 5 — Picker: builds PrizePicks-style slips and plays them in two simulated accounts.

Runs on its own schedule (.github/workflows/nfl_picker.yml), separately from the main
pipeline, reusing the latest projections the main run saved to memory/latest/.

Each run:
  1. Score legs: every line you pasted into the "Lines Inbox" tab (your real PrizePicks
     board); if the inbox is empty, the bot's Suggested Picks lines instead.
  2. Build slips of 2-6 legs, Power (all must hit) and Flex (partial payouts), one leg per
     team so picks are not correlated, with positive expected value only.
  3. Grade risk by the chance the slip returns more than its stake:
       Green (Safe) >= 45%, Yellow (Moderate) 25-45%, Red (High) < 25%.
  4. Play like a user: slips are proposed early and placed (locked) within 24 hours of the
     first leg's kickoff, staked as a share of the current balance (Green 5%, Yellow 3%,
     Red 1.5%; at most 25% of the balance open at once). Each slip is played on:
       PrizePicks  one entry at standard payouts (a player who doesn't play is removed and
                   the slip pays at the smaller size, like PrizePicks does)
       Polymarket  no parlays exist, so the stake is split across each leg's own contract,
                   bought at the asking price (legs without a market are not available)
  5. Grade finished slips from the box score and settle both accounts.

Accounts start at $PICKER_BANKROLL (default $10, allowed $5-$100), counted from core.slips.RESET_AT.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, MEMORY, OUTPUT, PRIZEPICKS_BREAKEVEN, PROCESSED, STAT_COLUMNS
import core.feedback as feedback  # noqa: E402
import odds  # noqa: E402
import core.slips as core_slips  # noqa: E402
from core.tz import et_naive_to_ct  # noqa: E402
from core.slips import (INBOX_COLS, LEDGER_COLS, PLATFORMS, account_tab, balance, build_slips, ensure_columns,  # noqa: F401
                        load_csv, place_proposals, refresh_proposals, settle as settle_slips, slips_tab,
                        write_picker_tabs)

LATEST = MEMORY / "latest"
SLIPS_FILE = MEMORY / "picker_slips.csv.gz"
LEDGER_FILE = MEMORY / "picker_ledger.csv.gz"
FEEDBACK_FILE = MEMORY / "picker_feedback.json"
INBOX_TAB, SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB = "Lines Inbox", "Picker Slips", "Picker Account", "Picker Legs"
LOCAL_INBOX = OUTPUT.parent / "lines_inbox.csv"   # used when running without Google Sheets


def now_utc():
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------- legs
def pm_prices() -> dict:
    """{(normalized player, stat, line): (bid, ask, liquidity, market_id)} for Polymarket O/U props."""
    from markets import load_events, norm_name
    from picks import OU_TYPES
    out = {}
    for ev in load_events()[1]:  # empty if the snapshot is missing or stale
        if not ev.get("slug", "").endswith("player-props"):
            continue
        for m in ev.get("markets", []):
            stat = OU_TYPES.get(m.get("sportsMarketType"))
            if stat and m.get("line") is not None and m.get("bestBid") is not None and m.get("bestAsk") is not None:
                out[(norm_name(m["question"].split(":")[0]), stat, float(m["line"]))] = (
                    float(m["bestBid"]), float(m["bestAsk"]), float(m.get("liquidityNum") or 0), str(m.get("id")))
    return out


def build_feedback(slips) -> dict:
    """What the graded record tells the Picker: per (stat, side) how often the bot's chance came true (graded Suggested Picks),
    and per risk tier how settled slips did against their predicted chance of a profit."""
    import picks
    pk = picks.load()
    legs = {}
    if len(pk):
        g = pk[pk.result.isin(["HIT", "MISS"])]
        legs = feedback.leg_feedback(g.assign(p=pd.to_numeric(g.lean_pct, errors="coerce") / 100, y=(g.result == "HIT").astype(float)),
                                     "stat", "pick", "p", "y")
    fb = {"legs": legs, "tiers": feedback.tier_feedback(slips)}
    feedback.save(FEEDBACK_FILE, fb["legs"], fb["tiers"])
    core_slips.TIER_SCALE.clear()
    core_slips.TIER_SCALE.update(feedback.tier_scales(fb))
    return fb


def score_legs(dists: pd.DataFrame, inbox: pd.DataFrame, pp_margin: float, fb: dict | None = None,
               board: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every candidate leg with the model's probability for the better side."""
    from bot_predictor import over_prob
    from markets import norm_name
    import picks

    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    by_name = {(norm_name(r.player), r.stat): r for r in dists.itertuples()}
    pm = pm_prices()
    rows = []

    from bot_learner import state
    from core.market import DEFAULT_W, blend
    dec = state()["decisions"]
    w = dec.get("market_weight_by_type", {}).get("Player Prop", dec.get("market_weight", DEFAULT_W))  # learned on graded prop prices

    def add(r, line, source, note=""):
        # Polymarket: same player, stat and side, at the nearest listed line (what a user would buy).
        rungs = [(abs(k[2] - line), k[2], v) for k, v in pm.items() if k[0] == norm_name(r.player) and k[1] == r.stat]
        rungs = [x for x in rungs if x[0] <= max(1.0, 0.15 * line)]
        pm_line, q = (min(rungs)[1], min(rungs)[2]) if rungs else (np.nan, None)
        # Slips multiply leg chances, so overconfidence compounds: anchor each leg to the market's midpoint at the same line,
        # or to an even chance when there is no price at exactly this line (a board line is set near even odds).
        mid = (q[0] + q[1]) / 2 if q and pm_line == float(line) else 0.5
        p_over = float(blend(float(over_prob(r.dist, r.center, r.scale, line)), mid, w))
        pick = "OVER" if p_over >= 0.5 else "UNDER"
        p = max(p_over, 1 - p_over)
        p, muted = feedback.adjust_leg(p, r.stat, pick, fb or {})  # what graded results say about this stat and side
        if muted:
            return  # this group has kept running well under the bot's chance: out of new slips until it recovers
        price = (q[1] if pick == "OVER" else 1 - q[0]) if q else np.nan
        rows.append({"game_id": r.game_id, "kickoff": games.kickoff.get(r.game_id, ""), "player_id": r.player_id,
                     "player": r.player, "team": r.team, "opp": r.opp, "stat": r.stat, "line": float(line),
                     "pick": pick, "p": p, "projection": float(r.projection), "source": source,
                     "pm_line": pm_line, "pm_price": price, "pm_liquidity": q[2] if q else np.nan,
                     "pm_market": q[3] if q else "",
                     "note": note})

    unmatched = []
    for x in inbox.itertuples():
        key = (norm_name(str(x.Player)), str(x.Stat).strip())
        try:
            line = float(str(x.Line).strip())
        except ValueError:
            continue
        r = by_name.get(key)
        if r is None:
            unmatched.append(f"{x.Player} {x.Stat}")
            continue
        add(r, line, "Your board")
    if not rows and board is not None and len(board):  # empty inbox: the real PrizePicks / Underdog boards (The Odds API)
        for b in board.itertuples():
            r = dists.loc[b.ix]
            add(r, b.Line, f"{b.Book} board")
    if not rows:  # no board either: fall back to the bot's own Suggested Picks lines
        from bot_learner import MAX_TRUSTED_EDGE
        sugg = picks.suggest(dists, pp_margin, MAX_TRUSTED_EDGE, now_utc().strftime("%Y-%m-%d %H:%M"),
                             proj_path=LATEST / "player_projections.csv")
        for s in sugg.itertuples():
            r = by_name.get((norm_name(s.player), s.stat))
            if r is not None:
                add(r, s.line, s.line_source)
    legs = pd.DataFrame(rows)
    if unmatched:
        print("Picker: inbox lines not matched to a projection:", ", ".join(unmatched[:10]))
    return legs


def leg_results(legs, games, pg):
    """'HIT' / 'MISS' / 'VOID' (did not play or push) per leg, or None if not final yet."""
    out = []
    # Wait for the player stats, not just the final score (they land hours later); settling
    # earlier would read every leg as "did not play" and refund the slip.
    final = games.stats_final if "stats_final" in games else games.played
    for l in legs:
        if not bool(final.get(l["game_id"], False)):
            return None
        k = (l["game_id"], l["player_id"])
        if k not in pg.index:
            out.append("VOID")
            continue
        a = float(np.nan_to_num(pg.loc[k, STAT_COLUMNS[l["stat"]]]))
        out.append("VOID" if a == l["line"] else ("HIT" if (a > l["line"]) == (l["pick"] == "OVER") else "MISS"))
    return out


def legs_tab(legs) -> pd.DataFrame:
    if legs is None or legs.empty:
        return pd.DataFrame({"Note": ["No legs scored yet"]})
    l = legs.sort_values("p", ascending=False)
    return pd.DataFrame({
        "Player": l.player, "Team": l.team, "Opp": l.opp, "Stat": l.stat, "Line": l.line, "Pick": l.pick,
        "Chance %": (100 * l.p).round(1), "Projection": l.projection.round(1), "Line Source": l.source,
        "Polymarket Line": l.pm_line, "Polymarket Price ¢": (100 * l.pm_price).round(1),
        "Kickoff (CT)": et_naive_to_ct(l.kickoff).values,
        "Clears Flex Break-even": np.where(l.p >= PRIZEPICKS_BREAKEVEN["6-pick Flex"], "YES", "no"),
    })


def read_inbox():
    import publisher as P
    if P.sheets_configured():
        df = P.read_tab(P.gsheet(), INBOX_TAB)
        return df if len(df) else pd.DataFrame(columns=INBOX_COLS)
    return load_csv(LOCAL_INBOX, INBOX_COLS)


def settle(slips, ledger, stamp):
    """Settle placed slips whose games are final, grading legs from the compiled box scores."""
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["game_id", "player_id", "played"] + list(STAT_COLUMNS.values()))
    pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712
    return settle_slips(slips, ledger, stamp, lambda legs: leg_results(legs, games, pg))


def run(inbox: pd.DataFrame | None = None):
    from bot_learner import ET, state

    stamp = now_utc().strftime("%Y-%m-%d %H:%M")
    dists_path = LATEST / "prop_distributions.csv"
    if not dists_path.exists():
        print("Picker: no projections in memory yet; the main pipeline must run first")
        return
    dists = pd.read_csv(dists_path)
    if inbox is None:
        inbox = load_csv(LOCAL_INBOX, INBOX_COLS)
    slips = ensure_columns(load_csv(SLIPS_FILE))
    ledger = load_csv(LEDGER_FILE, LEDGER_COLS)

    # 1. Settle finished slips.
    slips, ledger = settle(slips, ledger, stamp)

    # 2. Replace last run's proposals with fresh ones (placed and settled slips are kept).
    pp_margin = state()["decisions"]["pp_margin"]
    fb = build_feedback(slips)
    board = None
    if odds.configured():
        try:  # PrizePicks / Underdog lines, once a day, paced to the Odds API credits shared with the NBA and NHL bots
            odds.fetch()
            if inbox.empty:
                board = odds.board(dists)
        except Exception as ex:  # noqa: BLE001 - extra; the suggested lines still work
            print(f"Picker: app board skipped ({ex})")
    legs = score_legs(dists, inbox, pp_margin, fb, board)
    now_et = datetime.now(ET).replace(tzinfo=None)
    if len(legs):
        legs = legs[pd.to_datetime(legs.kickoff) > now_et]
    new = build_slips(legs)
    slips = refresh_proposals(slips, new, stamp, CURRENT_SEASON,
                              int(pd.read_csv(LATEST / "game_predictions.csv").week.min()))

    # 3. Size every proposal from the banks, then place those within the betting window.
    slips, ledger = place_proposals(slips, ledger, now_et, stamp)

    slips.to_csv(SLIPS_FILE, index=False, compression="gzip")
    ledger.to_csv(LEDGER_FILE, index=False, compression="gzip")
    legs.to_csv(OUTPUT / "picker_legs.csv", index=False)
    print(f"Picker: {len(legs)} legs scored, {int((slips.status == 'proposed').sum())} proposed, "
          f"{int((slips.status == 'placed').sum())} placed, {int((slips.status == 'settled').sum())} settled; "
          + ", ".join(f"{p} ${balance(ledger, p):.2f}" for p in PLATFORMS))
    return slips, ledger, legs


def publish(slips, ledger, legs):
    """Write the Picker tabs (never touching Lines Inbox values or the main bot's tabs)."""
    import publisher as P
    from bot_preview import gameday_tab
    app = {}
    try:  # every app line with the bot's Over/Under estimate, logged and graded against the box score
        dists = pd.read_csv(LATEST / "prop_distributions.csv")
        bl = odds.log_lines(dists, now_utc().strftime("%Y-%m-%d %H:%M"))
        app = {"App Lines": odds.tab(dists), "App Line Accuracy": odds.accuracy_tab(bl)}
    except Exception as ex:  # noqa: BLE001
        print(f"Picker: app lines skipped ({ex})")
    tabs = {**app, SLIPS_TAB: slips_tab(slips), ACCOUNT_TAB: account_tab(slips, ledger), LEGS_TAB: legs_tab(legs),
            "Picker Feedback": feedback.tab(feedback.load(FEEDBACK_FILE)), "Best Bets": gameday_tab(MEMORY)}  # its slips change with every Picker run
    for name, df in tabs.items():
        df.to_csv(OUTPUT / f"{name.lower().replace(' ', '_')}.csv", index=False)
    if not P.sheets_configured():
        print("Picker: Google Sheets not configured; wrote CSVs to data/output")
        return
    write_picker_tabs(P.gsheet(), tabs, INBOX_TAB, INBOX_COLS, SLIPS_TAB, STAT_COLUMNS)
    print("Picker: updated Google Sheet tabs", ", ".join(tabs))


if __name__ == "__main__":
    out = run(read_inbox())
    if out:
        publish(*out)
