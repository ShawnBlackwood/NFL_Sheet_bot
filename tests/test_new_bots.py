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


def test_golf_withdrawal_gets_no_place():
    rows = []
    for rd in range(1, 5):
        for k in range(70):
            if k == 0 and rd == 4:
                continue  # player F0 withdrew before round 4 with three low rounds
            rows.append({"event_id": "9", "start": "2026-05-01T00:00Z", "player": f"F{k}", "round": rd,
                         "strokes": 60.0 if k == 0 else 70.0 + (k % 7)})
    hist = [{"event_id": "1", "start": "2026-01-01T00:00Z", "player": f"F{k}", "round": 1, "strokes": 70.0} for k in range(70)]
    r = pd.DataFrame(rows + hist)
    ev = pd.DataFrame([{"event_id": "9", "tour": "pga", "event": "Test Open", "start": "2026-05-01T00:00Z", "state": "post"}])
    b, _ = golf.backtest(r, ev, "2026-04-01", sims=200)
    wd = b[b.player == "F0"].iloc[0]
    assert pd.isna(wd.place) and bool(wd.made)


def test_baseball_failed_team_lookup_not_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(bb_col, "get", lambda url, params=None: calls.append(1) or None)
    bb_col._team_league.clear()
    assert bb_col.team_league(17, 2099) == {}
    assert bb_col.team_league(17, 2099) == {}
    assert len(calls) == 2


def load_live(bot):
    saved = {k: sys.modules.pop(k) for k in SHARED + ("live",) if k in sys.modules}
    path = str(ROOT / bot)
    sys.path.insert(0, path)
    try:
        return importlib.import_module("live")
    finally:
        sys.path.remove(path)
        for k in SHARED + ("live",):
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def test_baseball_learn_empty_history_and_dedupe(monkeypatch, tmp_path):
    live = load_live("baseball_predictor")
    monkeypatch.setattr(live, "CAL", tmp_path / "cal.json")
    out = live.learn(pd.DataFrame(), pd.DataFrame())          # first run: nothing to learn from, no crash
    assert set(out) == set(live.KINDS) and all(v["n"] == 0 for v in out.values())
    row = {"id": "7", "hs": 5.0, **{f"{k}_p": 0.6 for k in live.KINDS}, **{f"{k}_hit": 1 for k in live.KINDS}}
    seen = {}
    monkeypatch.setattr(live.calibrate, "learn", lambda path, groups: seen.update(groups) or {})
    live.learn(pd.DataFrame([row]), pd.DataFrame([row]))     # same game in back-test and live log counts once
    assert len(seen["ml"][0]) == 1


def test_baseball_team_total_prefix_names():
    pk = {"ml": ("Chicago", 0.6), "rl": ("Chicago", -1.5, 0.5), "total": ("Over", 8.5, 0.6), "tt": ("Chicago Cubs Over", 3.5, 0.6)}
    # away "Chicago Cubs" scored 5, home "Chicago" scored 2: the away team total is graded on the away runs
    assert bb.grade(pk, "Chicago", "Chicago Cubs", 2, 5)["tt_hit"] == 1


def test_baseball_bad_box_and_404(monkeypatch):
    real_get = bb_col.get
    monkeypatch.setattr(bb_col, "get", lambda *a, **k: {"teams": {"home": {"pitchers": [1]}}})
    assert bb_col.box(1) is False                            # malformed: skipped, no exception

    class R:
        status_code = 404
    calls = []
    monkeypatch.setattr(bb_col.requests, "get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setattr(bb_col.time, "sleep", lambda s: pytest.fail("no sleep on a 404"))
    assert real_get("x") == {} and len(calls) == 1


def test_mma_four_round_fights_use_their_own_curve():
    f = pd.DataFrame({"distance": [0] * 40 + [0] * 5, "length": [1.5] * 20 + [4.5] * 20 + [3.8] * 5,
                      "rounds_sched": [5] * 40 + [4] * 5})
    surv = mma.finish_survival(f)
    pr = mma.price(0.5, 0.4, 4, surv)
    assert set(pr["over"]) == {1.5, 2.5, 3.5}
    assert pr["over"][3.5] > 0.4          # finishes in round 4 still count past 3.5
    assert surv[3](2.0) == 0.0            # the 3-round fallback holds only finishes within 3 rounds


def test_baseball_box_needs_pitching_line_and_gives_up(monkeypatch):
    side = {"pitchers": [1], "players": {"ID1": {"person": {"fullName": "A"}, "stats": {"pitching": {}}}}}
    monkeypatch.setattr(bb_col, "get", lambda *a, **k: {"teams": {"home": side, "away": side}})
    assert bb_col.box(1) is False


def test_baseball_transient_box_failure_not_counted(monkeypatch):
    monkeypatch.setattr(bb_col, "get", lambda *a, **k: None)          # network failure
    assert bb_col.box(1) is None
    monkeypatch.setattr(bb_col, "get", lambda *a, **k: {"teams": {}})  # came back unusable
    assert bb_col.box(1) is False


def test_baseball_lookup_success_clears_failure(monkeypatch):
    bb_col._team_league.clear()
    bb_col._failed_lookups.clear()
    replies = iter([None, {"teams": [{"id": 1, "league": {"id": 131}}]}])
    monkeypatch.setattr(bb_col, "get", lambda *a, **k: next(replies))
    assert bb_col.team_league(17, 2099) == {}
    assert bb_col.team_league(17, 2099) == {1: 131}
    assert not bb_col._failed_lookups


def test_mma_missing_clock_in_last_round_is_unknown():
    f = pd.DataFrame({"date": ["2025-01-01"] * 2, "winner": [1, 1], "rounds_sched": [3, 3], "end_round": [3, 1],
                      "end_clock": [np.nan, np.nan], "weight_class": ["Lightweight"] * 2, "status": ["STATUS_FINAL"] * 2})
    d = mma.prep(f).distance
    assert np.isnan(d.iloc[0]) and d.iloc[1] == 0.0


def test_tennis_challenger_is_not_grass():
    ten = load("tennis_predictor")[1]
    assert ten.surface("ATP Challenger Lima") == "Hard" and ten.surface("Terra Wortmann Open Halle") == "Grass"
