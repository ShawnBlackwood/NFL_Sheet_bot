"""Tennis serve-model and Elo checks. Run: python3 -m pytest -q tests/test_tennis.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TENNIS = str(ROOT / "tennis_predictor")

# every bot has its own config/model/collector modules: load the tennis ones in isolation, then put the others back
_saved = {k: sys.modules.pop(k) for k in ("config", "model", "collector") if k in sys.modules}
sys.path.insert(0, TENNIS)
try:
    import collector
    import model
finally:
    sys.path.remove(TENNIS)
    for k in ("config", "model", "collector"):
        sys.modules.pop(k, None)
    sys.modules.update(_saved)

import pandas as pd  # noqa: E402
import pytest  # noqa: E402


def test_hold_and_tiebreak_symmetry():
    assert abs(model.hold(0.5) - 0.5) < 1e-9
    assert abs(model.tiebreak(0.64, 0.64) - 0.5) < 1e-9
    assert 0.8 < model.hold(0.645) < 0.85


def test_distributions_sum_to_one_and_even_match():
    for bo in (3, 5):
        d = model.match_dist(0.62, 0.62, bo)
        assert abs(sum(d.values()) - 1) < 1e-9
        assert abs(model.win_chance(0.62, 0.62, bo) - 0.5) < 1e-9
    assert sum(model.set_dist(0.6, 0.6).values()) == pytest.approx(1.0)


def test_serve_pair_hits_target_and_bo5_stretches():
    a, b = model.serve_pair(0.7, 0.64, 3)
    assert a > b
    assert model.win_chance(a, b, 3) == pytest.approx(0.7, abs=0.02)
    assert model.bo5_from_bo3(0.7) > 0.7
    assert model.bo5_from_bo3(0.5) == pytest.approx(0.5, abs=1e-6)


def test_picks_and_grading():
    mk = model.markets(0.75, "ATP", "Hard", 3)
    pk = model.picks(mk, "A", "B", 3)
    assert pk["winner"][0] == "A" and pk["fair_spread"] < 0
    g = model.grade_row(pk, "A", "B", winner=1, g1=12, g2=4, s1=2, s2=0)
    assert g["winner_hit"] == 1
    total_side, line, _ = pk["total"]
    assert g["total_hit"] == int((16 > line) == (total_side == "Over"))


def test_elo_moves_toward_winner():
    R = model.Ratings()
    R.update("A", "B", "Clay", True, "2026-01-01")
    assert R.r["A"] > R.r["B"] and R.rs[("A", "Clay")] > 1500
    assert R.chance("A", "B", "Clay") > 0.5


def test_surface_names():
    assert collector.surface("Roland Garros") == "Clay"
    assert collector.surface("Libéma Open") == "Grass"
    assert collector.surface("Australian Open") == "Hard"


def test_history_accepts_naive_dates():
    m = pd.DataFrame([{"id": str(i), "tour": "ATP", "tournament": "Australian Open", "major": False, "round": "Round 1",
                       "date": f"2025-0{1 + i % 6}-1{i % 9} 10:00", "state": "post", "status": "STATUS_FINAL",
                       "p1": f"P{i % 5}", "p2": f"P{(i + 1) % 5}", "winner": 1, "g1": 12, "g2": 8, "s1": 2, "s2": 0}
                      for i in range(12)])
    R, bt = model.run_history(m, collector.surface, "2025-03-01", games_sample_days=60)
    assert len(bt) > 0
