"""Baseball, golf and combat-sports model checks. Run: python3 -m pytest -q tests/test_new_bots.py"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHARED = ("config", "model", "collector")


def load(bot):
    """Import one bot's model and collector without clashing with the other bots' modules of the same name."""
    saved = {k: sys.modules.pop(k) for k in SHARED if k in sys.modules}
    path = str(ROOT / bot)
    sys.path.insert(0, path)
    try:
        return importlib.import_module("model"), importlib.import_module("collector")
    finally:
        sys.path.remove(path)
        for k in SHARED:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


bb, bb_col = load("baseball_predictor")
golf, _ = load("golf_predictor")
mma, _ = load("combat_predictor")


def test_baseball_grid_and_markets():
    g = bb.grid(4.6, 4.3, 8.0)
    assert g.sum() == pytest.approx(1.0)
    assert np.trace(g) == pytest.approx(0.0, abs=1e-12)   # extra innings: no ties left
    mk = bb.markets(g)
    assert 0.5 < mk["home_win"] < 0.6
    assert mk["exp_total"] == pytest.approx(8.9 + 0.3, abs=0.6)
    pk = bb.picks(mk, "H", "A")
    assert pk["ml"][0] == "H"
    gr = bb.grade(pk, "H", "A", 5, 3)
    assert gr["ml_hit"] == 1


def test_baseball_innings_parse():
    assert bb_col.ip("6.2") == pytest.approx(6 + 2 / 3)
    assert bb_col.ip("") is None


def test_baseball_starter_factor():
    sp = {7: (10.0, 60.0), 8: (40.0, 60.0)}
    team = {"T": (50.0, 120.0)}
    assert bb.sp_factor(7, "T", sp, team) < 1 < bb.sp_factor(8, "T", sp, team)
    assert bb.sp_factor(None, "T", sp, team) == 1.0


def test_golf_skills_and_simulation():
    rows = []
    for ev in range(3):
        for rd in range(1, 5):
            for p, base in (("Good", 68), ("Avg", 70), ("Bad", 72)):
                for k in range(20):
                    rows.append({"event_id": str(ev), "start": f"2026-0{ev + 1}-01T00:00Z", "player": p if k == 0 else f"F{k}",
                                 "round": rd, "strokes": float(base if k == 0 else 70)})
    r = pd.DataFrame(rows).drop_duplicates(["event_id", "round", "player"])
    sk = golf.skills(r, pd.Timestamp("2026-06-01", tz="UTC"))
    assert sk["Good"][0] < sk["Avg"][0] < sk["Bad"][0]
    b, totals = golf.simulate(["Good", "Avg", "Bad"] + [f"F{k}" for k in range(1, 20)], sk, sims=2000)
    assert b.win.sum() == pytest.approx(1.0)
    assert b.iloc[0].player == "Good"
    m = golf.h2h(list(b.player), totals, [("Good", "Bad")])[0]
    assert m["a_win"] > 0.6


def test_mma_elo_and_pricing():
    st = mma.State(corner=0.0)
    row = pd.Series({"f1": "A", "f2": "B", "winner": 1, "distance": 0.0})
    st.update(row)
    assert st.p1("A", "B") > 0.5
    surv = {3: lambda L: 0.3, 5: lambda L: 0.4}
    pr = mma.price(0.6, 0.5, 3, surv)
    assert pr["over"][1.5] == pytest.approx(0.5 + 0.5 * 0.3)
    assert pr["f1_dec"] + pr["f1_finish"] + pr["f2_dec"] + pr["f2_finish"] == pytest.approx(1.0)
