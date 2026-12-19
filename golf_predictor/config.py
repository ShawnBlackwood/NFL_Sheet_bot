"""Golf: PGA Tour and DP World Tour stroke-play events from ESPN's golf scoreboard. Player skill is strokes per round against the
field (a home-made strokes-gained), and each tournament is simulated round by round with the cut, for win / top 5 / top 10 /
top 20 / make-cut chances and 72-hole head-to-head matchups. Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
OUTPUT = DATA / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)
MEMORY = Path(os.environ.get("GOLF_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("GOLF_SPREADSHEET_ID", "")

ESPN = "https://site.api.espn.com/apis/site/v2/sports/golf"
TOURS = {"pga": "PGA Tour", "eur": "DP World Tour"}
HISTORY_START = "2024-01-01"
BACKTEST_START = "2025-03-01"
STEP_DAYS = 3
HORIZON_DAYS = 8

HALF_LIFE_ROUNDS_DAYS = 240   # a round this many days old counts half
PRIOR_ROUNDS = 12             # rounds of 'unknown player' skill blended into everyone's record
UNKNOWN_SKILL = 1.0           # strokes per round worse than the field for a player with no record
ROUND_SD = 2.9                # round-to-round spread of one player's score (strokes)
SIMS = 20000
CUT_SIZE = 65                 # top 65 and ties make the cut (both tours)
