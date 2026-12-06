"""Pick'em slip engine shared by every sport.

Pure slip maths and the simulated-bank mechanics, moved out of nfl_predictor/bot_picker.py unchanged:
  * payout tables for PrizePicks (Power/Flex) and Underdog (Standard/Insured)
  * Poisson-binomial slip maths, risk grades (Green/Yellow/Red), slip building, stakes
  * simulated PrizePicks / Underdog / Polymarket accounts with a ledger, placement and settlement
  * the Picker Slips / Picker Account tables

A sport supplies (1) scored legs: a DataFrame with game_id, kickoff, player_id, player, team, opp, stat, line,
pick, p, projection, source, pm_line, pm_price, pm_liquidity, pm_market, note (optionally pm_bet: False keeps a
leg out of the Polymarket basket); and (2) a function that
returns HIT / MISS / VOID for a list of legs once their games are final (or None while they are not).
"""
import hashlib
import itertools
import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from core.gsheets import HEADER_FMT, clean, grid
from core.tz import et_naive_to_ct


# ---- simulated account and payout settings (moved from nfl_predictor/config.py)
# Simulated starting balance for each platform account (clamped to $5-$100).
PICKER_BANKROLL = float(min(max(float(os.environ.get("PICKER_BANKROLL", 10)), 5), 100))
# Soft reset (UTC, "YYYY-MM-DD HH:MM"): every account starts again at PICKER_BANKROLL from this moment. Slips placed before it
# keep their history (and still teach the Picker through core.feedback) but no longer count toward the balance, the money at
# risk or the account results. Every sport resets at the same moment so all accounts grow from the same starting point.
RESET_AT = os.environ.get("PICKER_RESET_AT", "2026-12-03 15:00")
# PrizePicks standard payout multipliers (vary by state and over time; update here if yours differ).
PP_POWER = {2: 3.0, 3: 5.0, 4: 10.0, 5: 20.0, 6: 37.5}
PP_FLEX = {3: {3: 2.25, 2: 1.25}, 4: {4: 5.0, 3: 1.5}, 5: {5: 10.0, 4: 2.0, 3: 0.4}, 6: {6: 25.0, 5: 2.0, 4: 0.4}}
# PrizePicks per-leg break-even win rates (from their standard payout tables).
PRIZEPICKS_BREAKEVEN = {"2-pick Power (3x)": 0.577, "3-pick Power (5x)": 0.585,
                        "5-pick Flex": 0.542, "6-pick Flex": 0.542}
# Risk grade from the chance a slip returns more than its stake.
RISK_GREEN_MIN, RISK_YELLOW_MIN = 0.45, 0.25
STAKE_PCT = {"Green": 0.05, "Yellow": 0.03, "Red": 0.015}
MAX_OPEN_EXPOSURE = 0.25  # never more than 25% of the balance open at once (scaled up with the risk factor, at most 60%)
# Risk factor (env PICKER_RISK_FACTOR, 0.25 - 3.0, default 1.0): how much of the bank goes on a slip. A slip's stake is its tier's
# share of the bank x the risk factor x a confidence multiplier (1x - 2x: 1x for a slip with no clear positive expected return, up
# to 2x as the chance it returns a profit rises), x the tier's feedback scale (what settled slips of that tier have really done),
# rounded to STAKE_STEP so a small bank still bets different amounts (whole dollars made every $10-bank slip $1).
RISK_FACTOR = float(np.clip(float(os.environ.get("PICKER_RISK_FACTOR", 1.0)), 0.25, 3.0))
MAX_SLIP_PCT = 0.10       # one slip never takes more than 10% of the bank x min(risk factor, 2)
TIER_SCALE = {}           # set by the Picker from core.feedback: {"Green": 1.1, ...}
STAKE_STEP = 0.25         # stakes are rounded to 25 cents
CONF_MAX = 2.0            # the most confident slip stakes this many times its tier's base share


def max_open() -> float:
    return min(MAX_OPEN_EXPOSURE * max(1.0, RISK_FACTOR), 0.6)
# Underdog Fantasy pick'em multipliers (standard published payouts; Underdog also adjusts some
# individual picks up or down, which can't be modelled here, so treat results as approximate).
UD_STANDARD = {2: 3.0, 3: 6.0, 4: 10.0, 5: 20.0, 6: 40.0}
UD_INSURED = {3: {3: 3.0, 2: 1.0}, 4: {4: 6.0, 3: 1.5}, 5: {5: 10.0, 4: 2.5}, 6: {6: 25.0, 5: 2.6}}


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

LEDGER_COLS = ["time", "platform", "slip_id", "kind", "amount", "note"]
INBOX_COLS = ["Player", "Stat", "Line", "Notes"]


def load_csv(path, cols=None):
    try:
        df = pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame(columns=cols or [])
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=cols or [])
    return df if len(df.columns) else pd.DataFrame(columns=cols or [])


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
    """Positive-EV slips, chosen per risk tier, with no two legs from the same game.

    The slip maths treats legs as independent. Two legs from one game are not (both Unders ride on a slow, low-scoring game;
    an Over and the other side's Under on the game script), so a same-game pair makes the slip's real chance differ from the
    one shown, usually for the worse on the profit side. Dec 4, 2026 audit: one leg per game per slip. The pool still keeps
    a leg from each team so a game's better leg can be used."""
    if legs.empty:
        return pd.DataFrame()
    min_leg = PRIZEPICKS_BREAKEVEN["6-pick Flex"]
    pool = (legs[legs.p >= min_leg].sort_values("p", ascending=False)
            .drop_duplicates("player_id").drop_duplicates(["team", "game_id"]).head(POOL_SIZE))
    pool = pool.reset_index(drop=True)
    games = pool.game_id.astype(str).values
    cands = []
    for n in range(2, 7):
        for combo in itertools.combinations(range(len(pool)), n):
            if len(set(games[list(combo)])) < n:  # two legs from one game: not independent
                continue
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
def since_reset(ledger):
    """Ledger rows of slips staked at or after the reset (a payout follows its stake, whenever it lands)."""
    if not len(ledger):
        return ledger
    t = ledger.time.astype(str)
    ids = set(ledger[(ledger.kind == "stake") & (t >= RESET_AT)].slip_id)
    return ledger[ledger.slip_id.isin(ids)]


def slips_since_reset(slips):
    if not len(slips) or "placed_at" not in slips:
        return slips
    placed = slips.placed_at.astype(object).where(slips.placed_at.notna(), "").astype(str)
    return slips[(placed >= RESET_AT) | (slips.status == "proposed")]


def balance(ledger, platform):
    led = since_reset(ledger)
    return PICKER_BANKROLL + (led[led.platform == platform].amount.sum() if len(led) else 0.0)


def open_exposure(slips, platform):
    slips = slips_since_reset(slips)
    if slips.empty:
        return 0.0
    return float(slips[slips.status == "placed"][COST[platform]].fillna(0).sum())


MIN_STAKE = 1.0  # no slip is ever staked under $1


def pm_basket(legs, stake):
    """Polymarket has no parlays: split the stake across legs that have a market, at the ask."""
    # Only legs whose Polymarket price passes the bet rule (core.market.bet_ok) are bought; legs without a pm_bet flag
    # (sports that do not set one) keep the old behaviour.
    avail = [l for l in legs if l.get("pm_price") == l.get("pm_price") and 0.02 < (l.get("pm_price") or 0) < 0.98
             and l.get("pm_bet", True)]
    if not avail:
        return [], 0.0
    per = stake / len(legs)  # same per-leg amount as an even split; unavailable legs stay in cash
    per = max(per, MIN_STAKE / len(avail))  # a slip never costs under $1
    basket = [{"player": l["player"], "stat": l["stat"], "line": l.get("pm_line", l["line"]), "pick": l["pick"],
               "price": l["pm_price"],
               "contracts": round(per / l["pm_price"], 4), "cost": round(per, 2), "game_id": l["game_id"],
               "player_id": l["player_id"]} for l in avail]
    return basket, round(per * len(avail), 2)


def belief(p_profit, ev) -> float:
    """0 - 1: how strongly the bot believes the slip returns a profit (needs a positive expected return)."""
    if p_profit is None or p_profit != p_profit or ev is None or ev != ev or ev <= 1.05:
        return 0.0
    return float(np.clip((p_profit - 0.20) / 0.50, 0.0, 1.0))


def conf_mult(conf) -> float:
    """1x - CONF_MAX x from a 0 - 1 confidence."""
    return 1.0 + (CONF_MAX - 1.0) * float(np.clip(np.nan_to_num(conf), 0.0, 1.0))


def round_stake(x) -> float:
    return float(max(MIN_STAKE, round(float(x) / STAKE_STEP) * STAKE_STEP))


def sized_stake(base_pct, bank, conf) -> float:
    """base_pct of the bank x the risk factor x the confidence multiplier, within the one-slip cap, never under $1."""
    pct = min(base_pct * RISK_FACTOR * conf_mult(conf), MAX_SLIP_PCT * min(RISK_FACTOR, 2.0))
    return round_stake(pct * bank)


def stake_pct(risk, p_profit=None, ev=None) -> float:
    pct = STAKE_PCT[risk] * RISK_FACTOR * conf_mult(belief(p_profit, ev)) * TIER_SCALE.get(risk, 1.0)
    return min(pct, MAX_SLIP_PCT * min(RISK_FACTOR, 2.0))


def stake_size(risk, bank, p_profit=None, ev=None):
    """Bank money for one slip, rounded to STAKE_STEP, never under $1: see the risk factor note above."""
    return round_stake(stake_pct(risk, p_profit, ev) * bank)


def plan_stakes(slips, ledger):
    """Give every proposed slip the money each platform's bank would put on it if placed now.

    Same rules as placement: Green 5% / Yellow 3% / Red 1.5% of the platform balance x the risk factor, x 1 - 2 by
    confidence (min $1),
    and all open plus planned slips together stay within MAX_OPEN_EXPOSURE of the balance.
    Earlier kickoffs get first call on the budget, since they are placed first."""
    slips = slips.copy()
    bank = {p: balance(ledger, p) for p in PLATFORMS}
    used = {p: open_exposure(slips, p) for p in PLATFORMS}
    room = lambda p, amt: amt <= bank[p] and used[p] + amt <= max_open() * bank[p]  # noqa: E731
    todo = slips[slips.status == "proposed"].sort_values("earliest_kickoff", kind="stable")
    for i, s in todo.iterrows():
        legs_i = json.loads(s.legs)
        pp = stake_size(s.risk, bank["PrizePicks"], s.p_profit, s.ev)
        if not room("PrizePicks", pp):
            slips.loc[i, ["pp_stake", "ud_stake", "pm_cost", "pm_basket", "pm_coverage", "stake_note"]] = [
                0.0, 0.0, 0.0, "[]", "", f"no stake: over the {max_open():.0%} money-at-risk limit"]
            continue
        notes = []
        ud = stake_size(s.risk, bank["Underdog"], s.get("ud_p_profit"), s.ud_ev)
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
            "; ".join([f"planned: placed within 24 hours of kickoff; {stake_pct(s.risk, s.p_profit, s.ev):.1%} of the bank "
                       f"(risk factor {RISK_FACTOR:g}, confidence {belief(s.p_profit, s.ev):.0%} = x{conf_mult(belief(s.p_profit, s.ev)):.2f})"] + notes)]
    return slips


def ledger_add(ledger, when, platform, slip_id, kind, amount, note=""):
    row = pd.DataFrame([{"time": when, "platform": platform, "slip_id": slip_id, "kind": kind,
                         "amount": round(float(amount), 2), "note": note}])
    return pd.concat([ledger, row], ignore_index=True) if len(ledger) else row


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
        "First Kickoff (CT)": et_naive_to_ct(s.earliest_kickoff).values,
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
    """One column per platform: balance, results, losses, results by risk and line source, ledger (all since the reset)."""
    rows = []
    old_led = ledger[~ledger.index.isin(since_reset(ledger).index)] if len(ledger) else ledger
    old_slips = slips[~slips.index.isin(slips_since_reset(slips).index)] if len(slips) else slips
    ledger, slips = since_reset(ledger), slips_since_reset(slips)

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

    add("Account", "Starting balance $", [PICKER_BANKROLL] * len(PLATFORMS),
        f"simulated; every account was reset to ${PICKER_BANKROLL:g} at {RESET_AT} UTC so all sports grow from the same start")
    add("Account", "Current balance $", each("balance"))
    add("Account", "Net profit / loss $", [round(stats[p]["balance"] - PICKER_BANKROLL, 2) for p in PLATFORMS])
    add("Account", "Money at risk now $", each("open"), f"cap: {max_open():.0%} of balance")
    add("Account", "Risk factor", [RISK_FACTOR] * len(PLATFORMS),
        "how hard the Picker stakes: x the tier's share of the bank, rising 0.75x-1.5x with its confidence the slip returns a profit; "
        "set PICKER_RISK_FACTOR (0.25-3)" + (f"; tier feedback scales: {TIER_SCALE}" if TIER_SCALE else ""))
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
    if len(old_led):
        n_old = int((old_slips.status == "settled").sum()) if len(old_slips) else 0
        n_open = int((old_slips.status == "placed").sum()) if len(old_slips) else 0
        add("Before the reset", "Net profit / loss $",
            [round(float(old_led[old_led.platform == p].amount.sum()), 2) for p in PLATFORMS],
            f"{n_old} slips settled before {RESET_AT} UTC" + (f"; {n_open} still open, settling outside the new balance" if n_open else "")
            + "; the Picker still learns from them")
    if len(ledger):
        led = ledger.copy()
        led["balance"] = led.groupby("platform").amount.cumsum() + PICKER_BANKROLL
        for r in led.tail(60).itertuples():
            add("Ledger", r.time, [r.amount if r.platform == p else None for p in PLATFORMS],
                f"{r.platform} {r.kind} · slip {r.slip_id} · {r.note} · balance ${r.balance:.2f}")
    return pd.DataFrame(rows, columns=["Section", "Item", *PLATFORMS, "Detail"])


RISK_COLORS = {"Green": ((0.72, 0.88, 0.74), (0.91, 0.96, 0.91)),
               "Yellow": ((1.0, 0.89, 0.5), (1.0, 0.97, 0.85)),
               "Red": ((0.96, 0.62, 0.62), (0.99, 0.9, 0.9))}


def drop_table_and_rules(sh, sheet_id):
    """Requests that remove the Slips table and its colour rules so they can be rebuilt to fit."""
    meta = sh.fetch_sheet_metadata({"fields": "sheets(properties.sheetId,tables.tableId,conditionalFormats,"
                                              "bandedRanges.bandedRangeId)"})
    sheet = next((x for x in meta.get("sheets", []) if x["properties"]["sheetId"] == sheet_id), {})
    # Rules first: deleting a table also removes the rules inside it, so the other order fails.
    req = [{"deleteConditionalFormatRule": {"sheetId": sheet_id, "index": 0}}
           for _ in sheet.get("conditionalFormats", [])]
    if not sheet.get("tables"):
        # No table yet (the tab held a one-line note): drop its row banding, which Sheets will not allow under a table.
        req += [{"deleteBanding": {"bandedRangeId": b["bandedRangeId"]}} for b in sheet.get("bandedRanges", [])]
    return req + [{"deleteTable": {"tableId": t["tableId"]}} for t in sheet.get("tables", [])]


def slips_table_requests(sheet_id, df):
    """Turn Picker Slips into a Sheets table: Risk is a dropdown column and rows are colour coded."""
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
        "name": "PickerSlips", "range": grid(sheet_id, 0, n_rows, 0, n_cols),
        "columnProperties": [{"columnIndex": i, "columnName": c, **col_type(c)} for i, c in enumerate(df.columns)]}}}]
    for risk, (strong, light) in RISK_COLORS.items():
        req.append({"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [grid(sheet_id, 1, n_rows, 0, n_cols)],
            "booleanRule": {"condition": {"type": "CUSTOM_FORMULA", "values": [{"userEnteredValue": f'=${letter}2="{risk}"'}]},
                            "format": {"backgroundColor": rgb(light)}}}}})
    for risk, (strong, light) in RISK_COLORS.items():
        req.append({"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [grid(sheet_id, 1, n_rows, risk_col, risk_col + 1)],
            "booleanRule": {"condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": risk}]},
                            "format": {"backgroundColor": rgb(strong), "textFormat": {"bold": True}}}}}})
    return req


# ---------------------------------------------------------------- run helpers
SLIP_DEFAULTS = [("slip_id", ""), ("mode", ""), ("n", 0), ("risk", ""), ("ev", np.nan), ("p_profit", np.nan),
                 ("p_all", np.nan), ("earliest_kickoff", ""), ("line_source", ""), ("legs", "[]"), ("status", ""),
                 ("pm_basket", "[]"), ("pp_stake", 0.0), ("pm_cost", 0.0), ("placed_at", ""),
                 ("ud_stake", 0.0), ("ud_payout", np.nan), ("ud_ev", np.nan), ("ud_p_profit", np.nan),
                 ("pm_coverage", ""), ("stake_note", ""), ("leg_results", ""), ("pp_payout", np.nan),
                 ("pm_payout", np.nan), ("settled_at", "")]


def ensure_columns(slips):
    """Add any missing slip columns (older memory files predate some of them)."""
    for c, d in SLIP_DEFAULTS:
        if c not in slips:
            slips[c] = d
        elif isinstance(d, str):
            slips[c] = slips[c].astype(object).where(slips[c].notna(), d)  # all-blank columns reload as numbers
    return slips


def settle(slips, ledger, stamp, results_fn):
    """Settle placed slips whose games are final. results_fn(legs) -> list of HIT/MISS/VOID, or None if not final."""
    for i, s in slips[slips.status == "placed"].iterrows():
        legs = json.loads(s.legs)
        res = results_fn(legs)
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
            r = results_fn([b])[0]
            pm_pay += b["cost"] if r == "VOID" else (b["contracts"] if r == "HIT" else 0.0)
        if s.pm_cost > 0:
            ledger = ledger_add(ledger, stamp, "Polymarket", s.slip_id, "payout", pm_pay)
        slips.loc[i, ["status", "leg_results", "pp_payout", "ud_payout", "pm_payout", "settled_at"]] = [
            "settled", ",".join(res), round(pay, 2), round(ud_pay, 2), round(pm_pay, 2), stamp]
    return slips, ledger


def refresh_proposals(slips, new, stamp, season, week):
    """Replace last run's proposals with fresh ones (placed and settled slips are kept)."""
    slips = slips[slips.status.isin(["placed", "settled"])]
    if len(new):
        new = new[~new.slip_id.isin(slips.slip_id)]
        new = new.assign(status="proposed", created=stamp, season=season, week=week)
        slips = pd.concat([slips, new], ignore_index=True)
    return slips


def place_proposals(slips, ledger, now_et, stamp):
    """Size every proposal from the banks, then place those within the betting window, like a user locking in
    entries. Placed slips keep the money they were given. now_et is a naive Eastern datetime."""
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
    return slips, ledger


def write_picker_tabs(sh, tabs, inbox_tab, inbox_cols, slips_tab_name, stat_choices):
    """Write the Picker tabs to a Google Sheet in a few batched calls, never touching the Lines Inbox values.

    tabs maps tab name -> DataFrame (it must include the Picker Slips tab, which becomes a table with a Risk
    dropdown and colour rules). The Lines Inbox is created once with a Stat dropdown and then only styled."""
    from core import styling as S
    existing = {ws.title: ws for ws in sh.worksheets()}
    new_tabs = [n for n in [inbox_tab, *tabs] if n not in existing]
    if new_tabs:
        sh.batch_update({"requests": [{"addSheet": {"properties": {"title": n}}} for n in new_tabs]})
        existing = {ws.title: ws for ws in sh.worksheets()}
        req = []
        if inbox_tab in new_tabs:
            iid = existing[inbox_tab].id
            sh.values_batch_update(body={"valueInputOption": "USER_ENTERED",
                                         "data": [{"range": f"'{inbox_tab}'!A1", "values": [inbox_cols]}]})
            req += [{"repeatCell": {"range": grid(iid, 0, 1, 0, 4), "cell": {"userEnteredFormat": HEADER_FMT},
                                    "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
                    {"repeatCell": {"range": grid(iid, 1, 300, 0, 3), "cell": {"userEnteredFormat": {
                        "backgroundColor": {"red": 1, "green": 0.97, "blue": 0.8}}}, "fields": "userEnteredFormat.backgroundColor"}},
                    {"setDataValidation": {"range": grid(iid, 1, 300, 1, 2), "rule": {"condition": {
                        "type": "ONE_OF_LIST", "values": [{"userEnteredValue": s} for s in sorted(stat_choices)]},
                        "showCustomUi": True, "strict": False}}},
                    {"updateSheetProperties": {"properties": {"sheetId": iid, "gridProperties": {"frozenRowCount": 1}},
                                               "fields": "gridProperties.frozenRowCount"}}]
        if req:
            sh.batch_update({"requests": req})
    sh.values_batch_clear(body={"ranges": [f"'{n}'" for n in tabs]})
    req = drop_table_and_rules(sh, existing[slips_tab_name].id)
    for name, df in tabs.items():
        ws = existing[name]
        rows, cols = len(df) + 1, max(len(df.columns), 1)
        req += [{"updateSheetProperties": {"properties": {"sheetId": ws.id, "gridProperties": {
                    "rowCount": max(rows + 1, 50), "columnCount": max(cols, 10), "frozenRowCount": 1}},
                    "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}},
                {"repeatCell": {"range": grid(ws.id, 0, 1, 0, cols), "cell": {"userEnteredFormat": HEADER_FMT},
                                "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}}
                if name != slips_tab_name else
                {"repeatCell": {"range": grid(ws.id, 0, 1, 0, max(cols, 10)), "cell": {"userEnteredFormat": {}},
                                "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
                # Reset number formats so a column that used to hold dates doesn't show numbers as dates.
                {"repeatCell": {"range": grid(ws.id, 1, max(rows + 1, 50), 0, max(cols, 10)),
                                "cell": {"userEnteredFormat": {}}, "fields": "userEnteredFormat.numberFormat"}}]
    sh.batch_update({"requests": req})
    sh.values_batch_update(body={"valueInputOption": "USER_ENTERED", "data": [
        {"range": f"'{n}'!A1", "values": [list(df.columns)] + clean(S.blank_repeats(n, df))}
        for n, df in tabs.items()]})
    slips_df = tabs[slips_tab_name]
    is_table = len(slips_df) > 0 and "Risk" in slips_df.columns  # an empty slate is a one-line note, not a table
    if is_table:
        sh.batch_update({"requests": slips_table_requests(existing[slips_tab_name].id, slips_df)})
    meta = S.sheet_metadata(sh)
    style = []
    for name, df in tabs.items():
        sid = existing[name].id
        style += S.style_requests(sid, name, df, meta.get(sid), table=name == slips_tab_name and is_table,
                                  keep_rules=name == slips_tab_name)
    iid = existing[inbox_tab].id
    style += S.style_requests(iid, inbox_tab, pd.DataFrame(columns=inbox_cols), meta.get(iid), user_tab=True)
    try:
        sh.batch_update({"requests": style})
    except Exception as e:  # styling must never stop the data from being saved
        print(f"WARNING: sheet styling failed: {e}")
