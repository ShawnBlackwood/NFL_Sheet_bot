"""Cheap regression tests for the pure helpers: Odds API pacing and pricing, NBA weak-stat filter, lineup name matching.
Run: python3 -m pytest -q tests   (or python3 tests/test_core.py)"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "nba_predictor", ROOT / "tools" / "lineup"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

from core import oddsapi

try:
    import odds as nba_odds  # nba_predictor/odds.py
except Exception:  # missing package or config: skip those tests rather than install anything
    nba_odds = None
try:
    import build as lineup
except Exception:
    lineup = None


def test_budget():
    dec6 = datetime(2026, 12, 6, tzinfo=timezone.utc)
    assert oddsapi.budget(None, 0.4, dec6) >= 10 ** 5
    assert oddsapi.budget(25, 0.4, dec6) == 0
    assert oddsapi.budget(381, 0.4, dec6) == 5


def test_prices():
    assert abs(oddsapi.no_vig_over(-110, -110) - 0.5) < 1e-9
    assert abs(oddsapi.american_prob(100) - 0.5) < 1e-9
    assert oddsapi.name_key("Shai Gilgeous-Alexander")[1].startswith("gilgeous")


def _log(n, right_frac):
    k = round(n * right_frac)
    return pd.DataFrame({"stat": ["ast"] * n, "p_over": [0.6] * n, "result": ["OVER"] * k + ["UNDER"] * (n - k)})


def test_weak_stats():
    if nba_odds is None:
        return
    empty = pd.DataFrame(columns=nba_odds.BOOK_COLS)
    assert nba_odds.weak_stats(empty) == {"ast"}
    assert nba_odds.weak_stats(_log(45, 0.66)) == set()
    assert nba_odds.weak_stats(_log(45, 0.40)) == {"ast"}


def test_mentions():
    if lineup is None:
        return
    assert lineup.mentions("Will FC Köln win?", "1. FC Köln")
    assert lineup.mentions("AZ vs Ajax", "AZ Alkmaar")
    assert not lineup.mentions("Ajax vs PSV", "AZ Alkmaar")
    assert not lineup.mentions("Leeds Utd vs Arsenal", "Manchester United")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("skipped:", [m for m, v in (("nba odds", nba_odds), ("lineup build", lineup)) if v is None])


def test_bot_entry_points_import_like_the_workflows():
    """Each workflow runs its bot from the bot's own folder with no PYTHONPATH: every module must reach `core` through
    config.py. (Dec 6, 2026: nba_predictor/odds.py imported core first and the NBA run crashed.)"""
    import os
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for folder, mod in (("nba_predictor", "odds"), ("nfl_predictor", "odds"), ("nhl_predictor", "odds")):
        r = subprocess.run(["python3", "-c", f"import {mod}"], cwd=os.path.join(root, folder), env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{folder}/{mod}.py: {r.stderr.strip().splitlines()[-1:]}"


def test_app_props():
    if lineup is None:
        return
    now = pd.Timestamp.now(tz="UTC")
    tip = (now + pd.Timedelta(hours=1)).isoformat()
    base = dict(_tip=tip, _gid="2026_14_DET_ATL", _stat="Receiving Yards", Stat="Receiving Yards", Lean="Over")
    a = pd.DataFrame([
        dict(base, Player="Amon-Ra St. Brown", App="PrizePicks", Line=60.5, Projection=75.0, **{"Chance %": 61.0}, Verdict="Strong"),
        dict(base, Player="Amon-Ra St. Brown", App="Underdog", Line=60.5, Projection=75.0, **{"Chance %": 61.0}, Verdict="Strong"),
        dict(base, Player="Amon-Ra St. Brown", App="Pick6", Line=59.5, Projection=75.0, **{"Chance %": 57.0}, Verdict="Playable"),
        dict(base, Player="Amon-Ra St. Brown", App="ParlayPlay", Line=64.5, Projection=75.0, **{"Chance %": 52.0}, Verdict="Pass"),
        dict(base, Player="Drake London", App="PrizePicks", Line=70.5, Projection=55.0, **{"Chance %": 60.0}, Verdict="Strong"),
    ])
    d = pd.DataFrame([dict(sport="NFL", id="401", aab="DET", hab="ATL",
                           ct=(now + pd.Timedelta(hours=1)).tz_convert("America/Chicago"))])
    real = lineup.memory
    lineup.memory = lambda branch, path: a if branch == "nfl-model-memory" else pd.DataFrame()
    try:
        out = lineup.app_props(d)
    finally:
        lineup.memory = real
    assert len(out) == 1, out  # Drake London's projection is under his Over line: dropped
    p = out[0]
    assert "PrizePicks" in p["pick"] and "Underdog" in p["pick"] and "60.5" in p["pick"], p["pick"]
    assert len(p["alts"]) == 1 and "Pick6" in p["alts"][0]["pick"], p["alts"]  # the Pass row (ParlayPlay) is ignored


def test_stakes_scale_with_confidence(monkeypatch):
    """A $10 bank still bets different amounts: more on confident slips and bets, within the one-slip cap, never under $1."""
    import pandas as pd
    from core import bet_account, slips
    monkeypatch.setattr(slips, "RISK_FACTOR", 2.0)  # what the workflows run with
    rf, cap = slips.RISK_FACTOR, slips.MAX_SLIP_PCT * min(slips.RISK_FACTOR, 2.0)
    low, high = slips.stake_size("Green", 10.0, 0.30, 1.02), slips.stake_size("Green", 10.0, 0.70, 1.40)
    assert low < high <= max(1.0, cap * 10.0) and low >= 1.0
    assert slips.stake_size("Red", 10.0, 0.05, 1.0) == 1.0
    for x in (low, high, slips.stake_size("Yellow", 37.0, 0.40, 1.2)):
        assert abs(x / slips.STAKE_STEP - round(x / slips.STAKE_STEP)) < 1e-9
    big = slips.stake_size("Green", 100.0, 0.70, 1.40)
    assert abs(big - min(slips.STAKE_PCT["Green"] * rf * slips.CONF_MAX, cap) * 100.0) <= slips.STAKE_STEP
    tip = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=2)).isoformat()
    now = pd.Timestamp.now(tz="UTC")
    stamp = "2099-01-01 00:00"
    cands = pd.DataFrame([{"bet_id": "a", "league": "CBB", "game_id": "1", "pick": "A", "spec": {}, "price": 0.50, "chance": 0.53, "tip_utc": tip},
                          {"bet_id": "b", "league": "CBB", "game_id": "2", "pick": "B", "spec": {}, "price": 0.50, "chance": 0.60, "tip_utc": tip}])
    acct = bet_account.place(bet_account.load(__import__("pathlib").Path("/nonexistent")), cands, stamp, now)
    st = dict(zip(acct.bet_id, acct.stake))
    if len(st) == 2:  # both fit under the money-at-risk limit at this risk factor
        assert st["a"] < st["b"]
    assert st["a"] >= 1.0


def test_app_props_parlayplay_is_comparison_only():
    """ParlayPlay's line never becomes the main pick (even at the highest chance), and a prop only ParlayPlay posts is left out."""
    if lineup is None:
        return
    now = pd.Timestamp.now(tz="UTC")
    base = dict(_tip=(now + pd.Timedelta(hours=1)).isoformat(), _gid="2026_14_DET_ATL", _stat="Receiving Yards",
                Stat="Receiving Yards", Lean="Over", Projection=80.0, Verdict="Strong")
    a = pd.DataFrame([
        dict(base, Player="Amon-Ra St. Brown", App="ParlayPlay", Line=55.5, **{"Chance %": 66.0}),
        dict(base, Player="Amon-Ra St. Brown", App="PrizePicks", Line=60.5, **{"Chance %": 61.0}),
        dict(base, Player="Jahmyr Gibbs", App="ParlayPlay", Line=30.5, **{"Chance %": 65.0}),
    ])
    d = pd.DataFrame([dict(sport="NFL", id="401", aab="DET", hab="ATL", ct=(now + pd.Timedelta(hours=1)).tz_convert("America/Chicago"))])
    real = lineup.memory
    lineup.memory = lambda branch, path: a if branch == "nfl-model-memory" else pd.DataFrame()
    try:
        out = lineup.app_props(d)
    finally:
        lineup.memory = real
    assert len(out) == 1 and "(PrizePicks)" in out[0]["pick"] and "60.5" in out[0]["pick"], out
    assert any("ParlayPlay" in x["pick"] for x in out[0]["alts"]), out[0]["alts"]  # still shown, for comparison


def _rule_history(seed=3):
    """Graded bets in time order: a wide-gap band (raw gap 20-30 pts) that wins steadily on many bets, and a narrow band
    (gap 6-12, priced 61-65c) that won on its first few bets and then loses."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(900):
        if i % 3 == 0:   # steady winner: priced 40c, bot says 65c, wins 50% (ROI +25%)
            rows.append((0.65, 0.40, float(rng.random() < 0.50)))
        elif i % 3 == 1:  # narrow band: priced 63c, bot says 72c; wins early, loses late
            rows.append((0.72, 0.63, float(rng.random() < (0.85 if i < 300 else 0.45))))
        else:             # small edges that lose
            rows.append((0.53, 0.50, float(rng.random() < 0.45)))
    p, c, y = map(np.array, zip(*rows))
    return p, c, y


def test_tune_rule_reaches_wide_gaps_and_prefers_big_samples(tmp_path):
    from core import market
    p, c, y = _rule_history()
    r = market.tune_rule(tmp_path / "rule.json", p, c, y, p_adj=0.4 * p + 0.6 * c, force=True)
    assert r["version"] == market.RULE_VERSION
    assert r["tuned"] and r["max_gap"] >= 0.25  # the 25-pt band is inside the rule the tuner keeps
    assert r["candidate"]["check_roi"] > 0


def test_tune_rule_reruns_when_grid_version_changes(tmp_path):
    import json
    from core import market
    path = tmp_path / "rule.json"
    path.write_text(json.dumps({**market.DEFAULT_RULE, "tuned": False, "version": 2,
                                "at": datetime.now(timezone.utc).isoformat()}))
    p, c, y = _rule_history()
    r = market.tune_rule(path, p, c, y, p_adj=0.4 * p + 0.6 * c)  # a fresh version-2 file must not short-circuit
    assert r["version"] == market.RULE_VERSION and "candidate" in r


def test_clv_table_bet_rule_row_uses_anchored_chances():
    from core import market
    p0 = np.array([0.60, 0.60, 0.60])
    price = np.array([0.50, 0.50, 0.50])
    adj = np.array([0.51, 0.51, 0.51])  # anchored edge 1 pt: under the 2.5-pt rule, though the raw gap is 10
    t = market.clv_table(p0, price, price + 0.01, np.array([1, 0, 1]), price, p_adj=adj)
    rule_row = t[t["Bot's edge when priced"].str.startswith("Bet rule")]
    assert rule_row.empty or int(rule_row.Sides.iloc[0]) == 0
    assert int(t[t["Bot's edge when priced"] == "Outside the bet rule"].Sides.iloc[0]) == 3
    raw = market.clv_table(p0, price, price + 0.01, np.array([1, 0, 1]), price)  # without p_adj: the raw-gap rule lets them in
    assert int(raw[raw["Bot's edge when priced"].str.startswith("Bet rule")].Sides.iloc[0]) == 3


def test_nba_app_lines_grade_after_a_reload_with_no_results(tmp_path):
    """Dec 19, 2026: the NBA and NFL app-line logs were saved with every result empty, reloaded with `result` as numbers, and
    grading crashed on 'OVER' (Invalid value for dtype float64) before saving, so no line was logged or graded after Dec 6."""
    if nba_odds is None:
        return
    path = tmp_path / "book_prop_log.csv.gz"
    rows = [{"game_id": "401", "date": "2026-12-06", "player_id": "7", "player": "A", "stat": "pts", "book": "PrizePicks",
             "line": 20.5, "p_over": 0.6, "book_over": 0.5, "projection": 22.0, "first_logged": "2026-12-06 05:23"},
            {"game_id": "401", "date": "2026-12-06", "player_id": "8", "player": "B", "stat": "pts", "book": "Underdog",
             "line": 10.5, "p_over": 0.4, "book_over": 0.5, "projection": 9.0, "first_logged": "2026-12-06 05:23"}]
    pd.DataFrame(rows, columns=nba_odds.BOOK_COLS).to_csv(path, index=False, compression="gzip")
    act = pd.DataFrame({"game_id": ["401"], "player_id": [7], "pts": [25.0]}).set_index(["game_id", "player_id"])
    old = nba_odds.BOOK_LOG, nba_odds.configured
    nba_odds.BOOK_LOG, nba_odds.configured = path, (lambda: False)
    try:
        log = nba_odds.log_lines(None, None, "2026-12-07 05:00", act, {"401"})
    finally:
        nba_odds.BOOK_LOG, nba_odds.configured = old
    assert log.result.tolist() == ["OVER", "VOID"]  # player 8 has no box score: void
    assert pd.read_csv(path).result.tolist() == ["OVER", "VOID"]
