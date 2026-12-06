"""Cheap regression tests for the pure helpers: Odds API pacing and pricing, NBA weak-stat filter, lineup name matching.
Run: python3 -m pytest -q tests   (or python3 tests/test_core.py)"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "nba_predictor", ROOT / "tools" / "lineup"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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
