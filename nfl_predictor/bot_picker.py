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

Accounts start at $PICKER_BANKROLL (default $100, allowed $50-$100).
"""
import hashlib
import itertools
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import (CURRENT_SEASON, MAX_OPEN_EXPOSURE, MEMORY, OUTPUT, PICKER_BANKROLL, PP_FLEX, PP_POWER, UD_INSURED,
                    UD_STANDARD,
                    PRIZEPICKS_BREAKEVEN, PROCESSED, RISK_GREEN_MIN, RISK_YELLOW_MIN, STAKE_PCT, STAT_COLUMNS)

LATEST = MEMORY / "latest"
SLIPS_FILE = MEMORY / "picker_slips.csv.gz"
LEDGER_FILE = MEMORY / "picker_ledger.csv.gz"
INBOX_TAB, SLIPS_TAB, ACCOUNT_TAB, LEGS_TAB = "Lines Inbox", "Picker Slips", "Picker Account", "Picker Legs"
LOCAL_INBOX = OUTPUT.parent / "lines_inbox.csv"   # used when running without Google Sheets
# Slips lock in on the first run inside this window before kickoff. It was 4 hours, but GitHub's
# scheduled runs are late and often skipped (Week 11: none ran on Sunday morning, so the 1 pm slips
# were never placed); 24 hours means the daily run always catches them.
PLACE_WINDOW = timedelta(hours=24)
POOL_SIZE = 12       # best legs considered for slips
MAX_SLIPS = 6        # per slate, like a disciplined user
LEG_REUSE = 2        # a leg can appear in at most two slips
MAX_SHARED_LEGS = 1  # two slips may share at most one leg, so they are different bets
TIER_QUOTA = {"Green": 3, "Yellow": 2, "Red": 1}
PLATFORMS = ("PrizePicks", "Underdog", "Polymarket")
# Pick'em platforms: payout tables for an all-must-hit slip ("Power" on PrizePicks, "Standard" on
# Underdog) and a partial-payout slip ("Flex" on PrizePicks, "Insured" on Underdog).
PICKEM = {"PrizePicks": {"Power": PP_POWER, "Flex": PP_FLEX, "names": {"Power": "Power", "Flex": "Flex"}},
          "Underdog": {"Power": UD_STANDARD, "Flex": UD_INSURED, "names": {"Power": "Standard", "Flex": "Insured"}}}
COST = {"PrizePicks": "pp_stake", "Underdog": "ud_stake", "Polymarket": "pm_cost"}
PAYOUT = {"PrizePicks": "pp_payout", "Underdog": "ud_payout", "Polymarket": "pm_payout"}
INBOX_COLS = ["Player", "Stat", "Line", "Notes"]


def now_utc():
    return datetime.now(timezone.utc)


LEDGER_COLS = ["time", "platform", "slip_id", "kind", "amount", "note"]


def load_csv(path, cols=None):
    try:
        df = pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame(columns=cols or [])
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=cols or [])
    return df if len(df.columns) else pd.DataFrame(columns=cols or [])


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


def score_legs(dists: pd.DataFrame, inbox: pd.DataFrame, pp_margin: float) -> pd.DataFrame:
    """Every candidate leg with the model's probability for the better side."""
    from bot_predictor import over_prob
    from markets import norm_name
    import picks

    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    by_name = {(norm_name(r.player), r.stat): r for r in dists.itertuples()}
    pm = pm_prices()
    rows = []

    def add(r, line, source, note=""):
        p_over = float(over_prob(r.dist, r.center, r.scale, line))
        pick = "OVER" if p_over >= 0.5 else "UNDER"
        p = max(p_over, 1 - p_over)
        # Polymarket: same player, stat and side, at the nearest listed line (what a user would buy).
        rungs = [(abs(k[2] - line), k[2], v) for k, v in pm.items() if k[0] == norm_name(r.player) and k[1] == r.stat]
        rungs = [x for x in rungs if x[0] <= max(1.0, 0.15 * line)]
        pm_line, q = (min(rungs)[1], min(rungs)[2]) if rungs else (np.nan, None)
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
    if not rows:  # empty inbox: fall back to the bot's own Suggested Picks lines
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


# ---------------------------------------------------------------- slips
def hits_distribution(ps):
    """P(exactly k legs hit) for independent legs (Poisson-binomial)."""
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return dist


def slip_math(ps, mode, platform="PrizePicks"):
    n, k = len(ps), hits_distribution(ps)
    tables = PICKEM[platform]
    table = {n: tables["Power"][n]} if mode == "Power" else tables["Flex"].get(n, {})
    ev = sum(k[h] * m for h, m in table.items())
    p_profit = sum(k[h] for h, m in table.items() if m > 1)
    return ev, p_profit, k[n]


def risk_grade(p_profit):
    return "Green" if p_profit >= RISK_GREEN_MIN else "Yellow" if p_profit >= RISK_YELLOW_MIN else "Red"


def build_slips(legs: pd.DataFrame) -> pd.DataFrame:
    """Positive-EV slips, chosen per risk tier, with no two legs from the same team."""
    if legs.empty:
        return pd.DataFrame()
    min_leg = PRIZEPICKS_BREAKEVEN["6-pick Flex"]
    pool = (legs[legs.p >= min_leg].sort_values("p", ascending=False)
            .drop_duplicates("player_id").drop_duplicates(["team", "game_id"]).head(POOL_SIZE))
    pool = pool.reset_index(drop=True)
    cands = []
    for n in range(2, 7):
        for combo in itertools.combinations(range(len(pool)), n):
            ps = pool.p.values[list(combo)]
            for mode in ("Power", "Flex") if n >= 3 else ("Power",):
                ev, p_profit, p_all = slip_math(ps, mode)
                if ev > 1.0:
                    cands.append((ev, p_profit, p_all, mode, combo))
    # Safest tier first, like a careful player: Green slips get first claim on the best legs,
    # then Yellow, then Red; within a tier, highest expected return first.
    cands.sort(key=lambda c: -c[0])
    used, chosen = {}, []
    for tier in ("Green", "Yellow", "Red"):
        taken = 0
        for ev, p_profit, p_all, mode, combo in cands:
            if risk_grade(p_profit) != tier or taken >= TIER_QUOTA[tier] or len(chosen) >= MAX_SLIPS:
                continue
            if any(used.get(i, 0) >= LEG_REUSE for i in combo):
                continue
            if any(len(set(combo) & set(c[4])) > MAX_SHARED_LEGS for c in chosen):
                continue
            chosen.append((ev, p_profit, p_all, mode, combo, tier))
            taken += 1
            for i in combo:
                used[i] = used.get(i, 0) + 1
    rows = []
    for ev, p_profit, p_all, mode, combo, tier in chosen:
        lg = pool.iloc[list(combo)]
        key = "|".join(sorted(f"{r.game_id}:{r.player_id}:{r.stat}:{r.line}:{r.pick}" for r in lg.itertuples())) + mode
        source = "Your board" if (lg.source == "Your board").all() else "Reference lines"
        ud_ev, ud_profit, _ = slip_math(lg.p.values, mode, "Underdog")
        rows.append({"slip_id": hashlib.sha1(key.encode()).hexdigest()[:10], "mode": mode, "n": len(lg), "risk": tier,
                     "line_source": source, "ud_ev": round(ud_ev, 4), "ud_p_profit": round(ud_profit, 4),
                     "ev": round(ev, 4), "p_profit": round(p_profit, 4), "p_all": round(p_all, 4),
                     "earliest_kickoff": str(min(lg.kickoff.astype(str))),
                     "legs": lg.to_json(orient="records")})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- accounts
def balance(ledger, platform):
    return PICKER_BANKROLL + (ledger[ledger.platform == platform].amount.sum() if len(ledger) else 0.0)


def open_exposure(slips, platform):
    if slips.empty:
        return 0.0
    return float(slips[slips.status == "placed"][COST[platform]].fillna(0).sum())


MIN_STAKE = 1.0  # no slip is ever staked under $1


def pm_basket(legs, stake):
    """Polymarket has no parlays: split the stake across legs that have a market, at the ask."""
    avail = [l for l in legs if l.get("pm_price") == l.get("pm_price") and 0.02 < (l.get("pm_price") or 0) < 0.98]
    if not avail:
        return [], 0.0
    per = stake / len(legs)  # same per-leg amount as an even split; unavailable legs stay in cash
    per = max(per, MIN_STAKE / len(avail))  # a slip never costs under $1
    basket = [{"player": l["player"], "stat": l["stat"], "line": l.get("pm_line", l["line"]), "pick": l["pick"],
               "price": l["pm_price"],
               "contracts": round(per / l["pm_price"], 4), "cost": round(per, 2), "game_id": l["game_id"],
               "player_id": l["player_id"]} for l in avail]
    return basket, round(per * len(avail), 2)


def stake_size(risk, bank):
    """Bank money for one slip: the risk level's share of the balance, in whole dollars, never under $1."""
    return float(max(MIN_STAKE, round(STAKE_PCT[risk] * bank)))


def plan_stakes(slips, ledger):
    """Give every proposed slip the money each platform's bank would put on it if placed now.

    Same rules as placement: Green 5% / Yellow 3% / Red 1.5% of the platform balance (min $1),
    and all open plus planned slips together stay within MAX_OPEN_EXPOSURE of the balance.
    Earlier kickoffs get first call on the budget, since they are placed first."""
    slips = slips.copy()
    bank = {p: balance(ledger, p) for p in PLATFORMS}
    used = {p: open_exposure(slips, p) for p in PLATFORMS}
    room = lambda p, amt: amt <= bank[p] and used[p] + amt <= MAX_OPEN_EXPOSURE * bank[p]  # noqa: E731
    todo = slips[slips.status == "proposed"].sort_values("earliest_kickoff", kind="stable")
    for i, s in todo.iterrows():
        legs_i = json.loads(s.legs)
        pp = stake_size(s.risk, bank["PrizePicks"])
        if not room("PrizePicks", pp):
            slips.loc[i, ["pp_stake", "ud_stake", "pm_cost", "pm_basket", "pm_coverage", "stake_note"]] = [
                0.0, 0.0, 0.0, "[]", "", "no stake: over the 25% money-at-risk limit"]
            continue
        notes = []
        ud = stake_size(s.risk, bank["Underdog"])
        if not s.ud_ev > 1.0:
            ud = 0.0
            notes.append("Underdog skipped: payouts not profitable on average")
        elif not room("Underdog", ud):
            ud = 0.0
            notes.append("Underdog skipped: money-at-risk limit")
        basket, cost = pm_basket(legs_i, pp)
        if cost > 0 and not room("Polymarket", cost):
            basket, cost = [], 0.0
            notes.append("Polymarket skipped: money-at-risk limit")
        used["PrizePicks"] += pp
        used["Underdog"] += ud
        used["Polymarket"] += cost
        slips.loc[i, ["pp_stake", "ud_stake", "pm_cost", "pm_basket", "pm_coverage", "stake_note"]] = [
            pp, ud, cost, json.dumps(basket), f"{len(basket)}/{len(legs_i)} legs",
            "; ".join(["planned: placed within 24 hours of kickoff"] + notes)]
    return slips


def ledger_add(ledger, when, platform, slip_id, kind, amount, note=""):
    row = pd.DataFrame([{"time": when, "platform": platform, "slip_id": slip_id, "kind": kind,
                         "amount": round(float(amount), 2), "note": note}])
    return pd.concat([ledger, row], ignore_index=True) if len(ledger) else row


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


def pickem_payout(results, mode, stake, platform="PrizePicks"):
    """Pick'em payout. A leg whose player doesn't play (or pushes) is removed and the slip pays at
    the smaller size, as both PrizePicks and Underdog do; under two live picks it is refunded."""
    live = [r for r in results if r != "VOID"]
    n, hits = len(live), sum(r == "HIT" for r in live)
    if n < 2 or not stake:
        return stake or 0.0
    t = PICKEM[platform]
    table = t["Flex"].get(n) if mode == "Flex" and n >= 3 else {n: t["Power"][n]}
    return stake * (table or {n: t["Power"][n]}).get(hits, 0.0)


def pp_payout(results, mode, stake):
    return pickem_payout(results, mode, stake, "PrizePicks")


def settle(slips, ledger, stamp):
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["game_id", "player_id", "played"] + list(STAT_COLUMNS.values()))
    pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712
    for i, s in slips[slips.status == "placed"].iterrows():
        legs = json.loads(s.legs)
        res = leg_results(legs, games, pg)
        if res is None:
            continue
        pay = pp_payout(res, s["mode"], s.pp_stake)
        hits = f"{sum(r == 'HIT' for r in res)}/{len(res)} hit"
        ledger = ledger_add(ledger, stamp, "PrizePicks", s.slip_id, "payout", pay, hits)
        ud_pay = pickem_payout(res, s["mode"], float(np.nan_to_num(s.get("ud_stake", 0.0))), "Underdog")
        if np.nan_to_num(s.get("ud_stake", 0.0)) > 0:
            ledger = ledger_add(ledger, stamp, "Underdog", s.slip_id, "payout", ud_pay, hits)
        pm_pay = 0.0
        for b in json.loads(s.pm_basket or "[]"):
            r = leg_results([{**b, "stat": b["stat"]}], games, pg)[0]
            pm_pay += b["cost"] if r == "VOID" else (b["contracts"] if r == "HIT" else 0.0)
        if s.pm_cost > 0:
            ledger = ledger_add(ledger, stamp, "Polymarket", s.slip_id, "payout", pm_pay)
        slips.loc[i, ["status", "leg_results", "pp_payout", "ud_payout", "pm_payout", "settled_at"]] = [
            "settled", ",".join(res), round(pay, 2), round(ud_pay, 2), round(pm_pay, 2), stamp]
    return slips, ledger


# ------------------------------------------------------------------ run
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
    slips = load_csv(SLIPS_FILE)
    ledger = load_csv(LEDGER_FILE, LEDGER_COLS)
    for c, d in [("slip_id", ""), ("mode", ""), ("n", 0), ("risk", ""), ("ev", np.nan), ("p_profit", np.nan),
                 ("p_all", np.nan), ("earliest_kickoff", ""), ("line_source", ""), ("legs", "[]"), ("status", ""), ("pm_basket", "[]"), ("pp_stake", 0.0), ("pm_cost", 0.0), ("placed_at", ""),
                 ("ud_stake", 0.0), ("ud_payout", np.nan), ("ud_ev", np.nan), ("ud_p_profit", np.nan),
                 ("pm_coverage", ""), ("stake_note", ""), ("leg_results", ""), ("pp_payout", np.nan), ("pm_payout", np.nan), ("settled_at", "")]:
        if c not in slips:
            slips[c] = d
        elif isinstance(d, str):
            slips[c] = slips[c].astype(object).where(slips[c].notna(), d)  # all-blank columns reload as numbers

    # 1. Settle finished slips.
    slips, ledger = settle(slips, ledger, stamp)

    # 2. Replace last run's proposals with fresh ones (placed and settled slips are kept).
    pp_margin = state()["decisions"]["pp_margin"]
    legs = score_legs(dists, inbox, pp_margin)
    now_et = datetime.now(ET).replace(tzinfo=None)
    if len(legs):
        legs = legs[pd.to_datetime(legs.kickoff) > now_et]
    new = build_slips(legs)
    slips = slips[slips.status.isin(["placed", "settled"])]
    if len(new):
        new = new[~new.slip_id.isin(slips.slip_id)]
        new = new.assign(status="proposed", created=stamp, season=CURRENT_SEASON,
                         week=int(pd.read_csv(LATEST / "game_predictions.csv").week.min()))
        slips = pd.concat([slips, new], ignore_index=True)

    # 3. Size every proposal from the banks, then place those within the betting window,
    #    like a user locking in entries. Placed slips keep the money they were given.
    slips = plan_stakes(slips, ledger)
    for i, s in slips[slips.status == "proposed"].iterrows():
        kick = pd.to_datetime(s.earliest_kickoff)
        if not (now_et < kick <= now_et + PLACE_WINDOW):
            continue
        if not s.pp_stake > 0:
            slips.loc[i, "status"] = "skipped (exposure limit)"
            continue
        legs_i = json.loads(s.legs)
        basket = json.loads(s.pm_basket)
        slips.loc[i, ["status", "placed_at", "stake_note"]] = ["placed", stamp, "placed"]
        ledger = ledger_add(ledger, stamp, "PrizePicks", s.slip_id, "stake", -s.pp_stake,
                            f"{s.risk} {s['mode']} {s.n}-pick")
        if s.ud_stake > 0:
            ud_name = PICKEM["Underdog"]["names"][s["mode"]]
            ledger = ledger_add(ledger, stamp, "Underdog", s.slip_id, "stake", -s.ud_stake,
                                f"{s.risk} {ud_name} {s.n}-pick")
        if s.pm_cost > 0:
            ledger = ledger_add(ledger, stamp, "Polymarket", s.slip_id, "stake", -s.pm_cost,
                                f"{len(basket)} of {len(legs_i)} legs as contracts")

    slips.to_csv(SLIPS_FILE, index=False, compression="gzip")
    ledger.to_csv(LEDGER_FILE, index=False, compression="gzip")
    legs.to_csv(OUTPUT / "picker_legs.csv", index=False)
    print(f"Picker: {len(legs)} legs scored, {int((slips.status == 'proposed').sum())} proposed, "
          f"{int((slips.status == 'placed').sum())} placed, {int((slips.status == 'settled').sum())} settled; "
          + ", ".join(f"{p} ${balance(ledger, p):.2f}" for p in PLATFORMS))
    return slips, ledger, legs


# ---------------------------------------------------------------- tabs
def leg_text(legs):
    return "\n".join(f"{l['player']} {l['stat']} {l['pick']} {l['line']:g} ({100 * l['p']:.0f}%)" for l in legs)


def slips_tab(slips) -> pd.DataFrame:
    if slips.empty:
        return pd.DataFrame({"Note": ["No slips yet. Paste PrizePicks lines into Lines Inbox, or wait for this "
                                      "week's projections."]})
    s = slips.copy()
    order = {"placed": 0, "proposed": 1, "settled": 2}
    s = s.assign(_o=s.status.map(order).fillna(3)).sort_values(["_o", "earliest_kickoff", "ev"],
                                                                ascending=[True, True, False])
    legs = [json.loads(x) for x in s.legs]
    def max_pay(stakes, platform):
        t = PICKEM[platform]
        return np.round([np.nan_to_num(st) * (t["Power"][n] if m == "Power" else t["Flex"].get(n, {}).get(n, 0))
                         for st, n, m in zip(stakes, s.n.astype(int), s["mode"])], 2)
    col = lambda c, d=np.nan: s[c] if c in s else pd.Series(d, index=s.index)  # noqa: E731
    pp_st, ud_st, pm_cost = col("pp_stake", 0.0).fillna(0), col("ud_stake", 0.0).fillna(0), col("pm_cost", 0.0).fillna(0)
    pm_max = [round(sum(b.get("contracts", 0) for b in json.loads(x or "[]")), 2) for x in col("pm_basket", "[]")]
    return pd.DataFrame({
        "Status": s.status.str.title(), "Risk": s.risk, "Lines": s.line_source,
        "Type": s["mode"] + " " + s.n.astype(int).astype(str) + "-pick",
        "Legs": [leg_text(l) for l in legs], "Chance All Hit %": (100 * s.p_all).round(1),
        "Chance of Profit %": (100 * s.p_profit).round(1), "Expected Return per $1": s.ev.round(2),
        "First Kickoff (ET)": s.earliest_kickoff.astype(str).str[:16],
        "Total Stake $": (pp_st + ud_st + pm_cost).round(2),
        "PrizePicks Stake $": pp_st.round(2),
        "PrizePicks Expected Payout $": (pp_st * s.ev).round(2),
        "PrizePicks Max Payout $": max_pay(pp_st, "PrizePicks"),
        "PrizePicks Payout $": col("pp_payout"),
        "Underdog Type": s["mode"].map(PICKEM["Underdog"]["names"]),
        "Underdog Return per $1": col("ud_ev").round(2), "Underdog Chance of Profit %": (100 * col("ud_p_profit")).round(1),
        "Underdog Stake $": ud_st.round(2),
        "Underdog Expected Payout $": (ud_st * col("ud_ev").fillna(0)).round(2),
        "Underdog Max Payout $": max_pay(ud_st, "Underdog"),
        "Underdog Payout $": col("ud_payout"),
        "Polymarket Legs Available": col("pm_coverage", "").fillna(""),
        "Polymarket Cost $": pm_cost.round(2), "Polymarket Max Payout $": pm_max,
        "Polymarket Payout $": col("pm_payout"),
        "Stake Note": col("stake_note", "").fillna(""),
        "Leg Results": col("leg_results", "").fillna(""), "Placed (UTC)": col("placed_at", "").fillna(""),
    })


def account_tab(slips, ledger) -> pd.DataFrame:
    """One column per platform: balance, results, losses, results by risk and line source, ledger."""
    rows = []

    def add(section, item, values, detail=""):
        rows.append([section, item, *values, detail])

    stats = {}
    for plat in PLATFORMS:
        led = ledger[ledger.platform == plat] if len(ledger) else ledger
        bal = PICKER_BANKROLL + (led.amount.cumsum() if len(led) else pd.Series(dtype=float))
        cost_c, pay_c = COST[plat], PAYOUT[plat]
        done = (slips[(slips.status == "settled") & (slips[cost_c].fillna(0) > 0)]
                if len(slips) and cost_c in slips else slips.iloc[0:0])
        net = (done[pay_c].astype(float) - done[cost_c].astype(float)) if len(done) else pd.Series(dtype=float)
        path = np.r_[PICKER_BANKROLL, bal.values] if len(bal) else np.array([PICKER_BANKROLL])
        staked = -led[led.kind == "stake"].amount.sum() if len(led) else 0.0
        open_ = open_exposure(slips, plat) if len(slips) and cost_c in slips else 0.0
        stats[plat] = {
            "balance": PICKER_BANKROLL + (led.amount.sum() if len(led) else 0.0), "staked": staked,
            "returned": led[led.kind == "payout"].amount.sum() if len(led) else 0.0, "open": open_,
            "settled_staked": staked - open_, "settled": len(done), "winners": int((net > 0).sum()),
            "lost": float(-net[net < 0].sum()) if len(net) else 0.0,
            "biggest_loss": float(-net.min()) if len(net) and net.min() < 0 else 0.0,
            "drawdown": float((np.maximum.accumulate(path) - path).max()),
        }

    def each(key, f=lambda v: round(v, 2)):
        return [f(stats[p][key]) for p in PLATFORMS]

    add("Account", "Starting balance $", [PICKER_BANKROLL] * len(PLATFORMS), "simulated; set PICKER_BANKROLL ($50-$100)")
    add("Account", "Current balance $", each("balance"))
    add("Account", "Net profit / loss $", [round(stats[p]["balance"] - PICKER_BANKROLL, 2) for p in PLATFORMS])
    add("Account", "Money at risk now $", each("open"), f"cap: {MAX_OPEN_EXPOSURE:.0%} of balance")
    planned = slips[slips.status == "proposed"] if len(slips) else slips
    add("Account", "Planned for proposed slips $",
        [round(float(planned[COST[p]].fillna(0).sum()), 2) if len(planned) and COST[p] in planned else 0.0
         for p in PLATFORMS], "taken from the bank when each slip is placed (within 24 hours of kickoff)")
    add("Results", "Total staked $", each("staked"))
    add("Results", "Total returned $", each("returned"))
    add("Results", "ROI on settled slips", [round((stats[p]["returned"] - stats[p]["settled_staked"]) / stats[p]["settled_staked"], 3)
                                            if stats[p]["settled_staked"] > 0 else None for p in PLATFORMS],
        "profit divided by money staked on settled slips")
    add("Results", "Settled slips", each("settled", int))
    add("Results", "Winning slips", each("winners", int))
    add("Losses", "Total lost on losing slips $", each("lost"))
    add("Losses", "Biggest single loss $", each("biggest_loss"))
    add("Losses", "Largest drop from a peak $", each("drawdown"), "worst peak-to-trough fall in the balance")
    if len(slips):
        done = slips[slips.status == "settled"]
        for label, groups in (("By risk", [(t, done.risk == t) for t in ("Green", "Yellow", "Red")]),
                              ("By line source", [(src, done.line_source == src) for src in ("Your board", "Reference lines")])):
            for name, mask in groups:
                d = done[mask]
                if not len(d):
                    continue
                vals, nets = [], []
                for p in PLATFORMS:
                    played = d[d[COST[p]].fillna(0) > 0] if COST[p] in d else d.iloc[0:0]
                    vals.append(f"{int((played[PAYOUT[p]] > played[COST[p]]).sum())} / {len(played)}")
                    nets.append(f"{p} ${(played[PAYOUT[p]] - played[COST[p]]).sum():.2f}")
                note = "" if name != "Reference lines" else " (practice: reference lines flatter results)"
                add(label, f"{name}: won / played", vals, "net: " + "; ".join(nets) + note)
    if len(ledger):
        led = ledger.copy()
        led["balance"] = led.groupby("platform").amount.cumsum() + PICKER_BANKROLL
        for r in led.tail(60).itertuples():
            add("Ledger", r.time, [r.amount if r.platform == p else None for p in PLATFORMS],
                f"{r.platform} {r.kind} · slip {r.slip_id} · {r.note} · balance ${r.balance:.2f}")
    return pd.DataFrame(rows, columns=["Section", "Item", *PLATFORMS, "Detail"])


def legs_tab(legs) -> pd.DataFrame:
    if legs is None or legs.empty:
        return pd.DataFrame({"Note": ["No legs scored yet"]})
    l = legs.sort_values("p", ascending=False)
    return pd.DataFrame({
        "Player": l.player, "Team": l.team, "Opp": l.opp, "Stat": l.stat, "Line": l.line, "Pick": l.pick,
        "Chance %": (100 * l.p).round(1), "Projection": l.projection.round(1), "Line Source": l.source,
        "Polymarket Line": l.pm_line, "Polymarket Price ¢": (100 * l.pm_price).round(1),
        "Kickoff (ET)": l.kickoff.astype(str).str[:16],
        "Clears Flex Break-even": np.where(l.p >= PRIZEPICKS_BREAKEVEN["6-pick Flex"], "YES", "no"),
    })


def publish(slips, ledger, legs):
    """Write the Picker tabs (never touching Lines Inbox values or the main bot's tabs)."""
    import publisher as P
    from bot_preview import gameday_tab
    tabs = {SLIPS_TAB: slips_tab(slips), ACCOUNT_TAB: account_tab(slips, ledger), LEGS_TAB: legs_tab(legs),
            "Best Bets": gameday_tab(MEMORY)}  # its slips change with every Picker run
    for name, df in tabs.items():
        df.to_csv(OUTPUT / f"{name.lower().replace(' ', '_')}.csv", index=False)
    if not P.sheets_configured():
        print("Picker: Google Sheets not configured; wrote CSVs to data/output")
        return
    sh = P.gsheet()
    existing = {ws.title: ws for ws in sh.worksheets()}
    new_tabs = [n for n in [INBOX_TAB, *tabs] if n not in existing]
    if new_tabs:
        sh.batch_update({"requests": [{"addSheet": {"properties": {"title": n}}} for n in new_tabs]})
        existing = {ws.title: ws for ws in sh.worksheets()}
        req = []
        if INBOX_TAB in new_tabs:
            iid = existing[INBOX_TAB].id
            sh.values_batch_update(body={"valueInputOption": "USER_ENTERED",
                                         "data": [{"range": f"'{INBOX_TAB}'!A1", "values": [INBOX_COLS]}]})
            req += [{"repeatCell": {"range": P.grid(iid, 0, 1, 0, 4), "cell": {"userEnteredFormat": P.HEADER_FMT},
                                    "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
                    {"repeatCell": {"range": P.grid(iid, 1, 300, 0, 3), "cell": {"userEnteredFormat": {
                        "backgroundColor": {"red": 1, "green": 0.97, "blue": 0.8}}}, "fields": "userEnteredFormat.backgroundColor"}},
                    {"setDataValidation": {"range": P.grid(iid, 1, 300, 1, 2), "rule": {"condition": {
                        "type": "ONE_OF_LIST", "values": [{"userEnteredValue": s} for s in sorted(STAT_COLUMNS)]},
                        "showCustomUi": True, "strict": False}}},
                    {"updateSheetProperties": {"properties": {"sheetId": iid, "gridProperties": {"frozenRowCount": 1}},
                                               "fields": "gridProperties.frozenRowCount"}}]
        if req:
            sh.batch_update({"requests": req})
    sh.values_batch_clear(body={"ranges": [f"'{n}'" for n in tabs]})
    req = drop_table_and_rules(sh, existing[SLIPS_TAB].id)
    for name, df in tabs.items():
        ws = existing[name]
        rows, cols = len(df) + 1, max(len(df.columns), 1)
        req += [{"updateSheetProperties": {"properties": {"sheetId": ws.id, "gridProperties": {
                    "rowCount": max(rows + 1, 50), "columnCount": max(cols, 10), "frozenRowCount": 1}},
                    "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}},
                {"repeatCell": {"range": P.grid(ws.id, 0, 1, 0, cols), "cell": {"userEnteredFormat": P.HEADER_FMT},
                                "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}}
                if name != SLIPS_TAB else
                {"repeatCell": {"range": P.grid(ws.id, 0, 1, 0, max(cols, 10)), "cell": {"userEnteredFormat": {}},
                                "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
                # Reset number formats so a column that used to hold dates doesn't show numbers as dates.
                {"repeatCell": {"range": P.grid(ws.id, 1, max(rows + 1, 50), 0, max(cols, 10)),
                                "cell": {"userEnteredFormat": {}}, "fields": "userEnteredFormat.numberFormat"}}]
    sh.batch_update({"requests": req})
    sh.values_batch_update(body={"valueInputOption": "USER_ENTERED", "data": [
        {"range": f"'{n}'!A1", "values": [list(df.columns)] + P.clean(__import__("sheet_style").blank_repeats(n, df))}
        for n, df in tabs.items()]})
    slips_df = tabs[SLIPS_TAB]
    is_table = len(slips_df) > 0
    if is_table:
        sh.batch_update({"requests": slips_table_requests(existing[SLIPS_TAB].id, slips_df)})
    import sheet_style as S
    meta = S.sheet_metadata(sh)
    style = []
    for name, df in tabs.items():
        sid = existing[name].id
        style += S.style_requests(sid, name, df, meta.get(sid), table=name == SLIPS_TAB and is_table,
                                  keep_rules=name == SLIPS_TAB)
    iid = existing[INBOX_TAB].id
    style += S.style_requests(iid, INBOX_TAB, pd.DataFrame(columns=INBOX_COLS), meta.get(iid), user_tab=True)
    try:
        sh.batch_update({"requests": style})
    except Exception as e:  # styling must never stop the data from being saved
        print(f"WARNING: sheet styling failed: {e}")
    print("Picker: updated Google Sheet tabs", ", ".join(tabs))


# Risk colours: a strong colour on the Risk cell, a light tint across the rest of the row.
RISK_COLORS = {"Green": ((0.72, 0.88, 0.74), (0.91, 0.96, 0.91)),
               "Yellow": ((1.0, 0.89, 0.5), (1.0, 0.97, 0.85)),
               "Red": ((0.96, 0.62, 0.62), (0.99, 0.9, 0.9))}


def drop_table_and_rules(sh, sheet_id):
    """Requests that remove the Slips table and its colour rules so they can be rebuilt to fit."""
    meta = sh.fetch_sheet_metadata({"fields": "sheets(properties.sheetId,tables.tableId,conditionalFormats)"})
    sheet = next((x for x in meta.get("sheets", []) if x["properties"]["sheetId"] == sheet_id), {})
    # Rules first: deleting a table also removes the rules inside it, so the other order fails.
    req = [{"deleteConditionalFormatRule": {"sheetId": sheet_id, "index": 0}}
           for _ in sheet.get("conditionalFormats", [])]
    return req + [{"deleteTable": {"tableId": t["tableId"]}} for t in sheet.get("tables", [])]


def slips_table_requests(sheet_id, df):
    """Turn Picker Slips into a Sheets table: Risk is a dropdown column and rows are colour coded."""
    import publisher as P
    rgb = lambda c: dict(zip(("red", "green", "blue"), c))  # noqa: E731
    n_rows, n_cols = len(df) + 1, len(df.columns)
    risk_col = list(df.columns).index("Risk")
    letter = chr(ord("A") + risk_col)

    def col_type(name):
        if name == "Risk":
            return {"columnType": "DROPDOWN", "dataValidationRule": {"condition": {
                "type": "ONE_OF_LIST", "values": [{"userEnteredValue": r} for r in RISK_COLORS]}}}
        if name.endswith("$"):
            return {"columnType": "CURRENCY"}
        return {"columnType": "DOUBLE" if pd.api.types.is_numeric_dtype(df[name]) else "TEXT"}

    req = [{"addTable": {"table": {
        "name": "PickerSlips", "range": P.grid(sheet_id, 0, n_rows, 0, n_cols),
        "columnProperties": [{"columnIndex": i, "columnName": c, **col_type(c)} for i, c in enumerate(df.columns)]}}}]
    for risk, (strong, light) in RISK_COLORS.items():
        req.append({"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [P.grid(sheet_id, 1, n_rows, 0, n_cols)],
            "booleanRule": {"condition": {"type": "CUSTOM_FORMULA", "values": [{"userEnteredValue": f'=${letter}2="{risk}"'}]},
                            "format": {"backgroundColor": rgb(light)}}}}})
    for risk, (strong, light) in RISK_COLORS.items():
        req.append({"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [P.grid(sheet_id, 1, n_rows, risk_col, risk_col + 1)],
            "booleanRule": {"condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": risk}]},
                            "format": {"backgroundColor": rgb(strong), "textFormat": {"bold": True}}}}}})
    return req


def read_inbox():
    import publisher as P
    if P.sheets_configured():
        df = P.read_tab(P.gsheet(), INBOX_TAB)
        return df if len(df) else pd.DataFrame(columns=INBOX_COLS)
    return load_csv(LOCAL_INBOX, INBOX_COLS)


if __name__ == "__main__":
    out = run(read_inbox())
    if out:
        publish(*out)
