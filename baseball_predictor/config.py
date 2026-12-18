"""Baseball: MLB plus the winter leagues (Dominican, Venezuelan, Mexican Pacific, Puerto Rico, Australia) from the MLB Stats API.
Team run model (attack / pitching-and-defence / home edge) with a starting-pitcher adjustment, priced for the moneyline, run line,
total runs and team totals. Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
OUTPUT = DATA / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)
MEMORY = Path(os.environ.get("BASEBALL_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("BASEBALL_SPREADSHEET_ID", "")

API = "https://statsapi.mlb.com/api/v1"
SPORTS = {1: "MLB", 17: "Winter"}
# league id -> sheet tab name. Arizona Fall League (prospects) and the Caribbean Series (all-star rosters) are left out.
LEAGUES = {103: "MLB", 104: "MLB", 131: "Dominican (LIDOM)", 135: "Venezuela (LVBP)", 132: "Mexico Pacific (LMP)",
           133: "Puerto Rico (LBPRC)", 595: "Australia (ABL)"}
GAME_TYPES = {"R", "F", "D", "L", "W"}   # regular season and playoffs
HISTORY_START = "2024-10-01"             # two winter seasons and the 2025-26 MLB seasons
BACKTEST_START = "2025-03-01"
HORIZON_DAYS = 3
HALF_LIFE_DAYS = {"MLB": 150, "default": 120}  # a result this many days old counts half (tuned on the 2025-26 back-test)
RIDGE = 0.03
# expected runs pulled toward the league average (log scale). Winter rosters churn week to week, so their team ratings are
# trusted much less: with less, the winter moneylines were worse than "always take the home team" in the back-test.
SHRINK = {"MLB": 0.45, "default": 0.6}
SP_PRIOR_IP = 40.0     # innings of league-average pitching blended into every starter's record
SP_SHARE = 0.55        # share of the opponent's runs a starter is responsible for
