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
