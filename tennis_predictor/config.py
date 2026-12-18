"""Tennis: ATP and WTA singles. Surface Elo for the match winner, and a point-by-point serve model (fitted to that Elo chance) for
set spreads, total games and game spreads. Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
OUTPUT = DATA / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)
MEMORY = Path(os.environ.get("TENNIS_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("TENNIS_SPREADSHEET_ID", "")

# ESPN's "atp" scoreboard carries both tours (men's and women's draws); a date returns every tournament running that day, all rounds.
ESPN = "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"
HISTORY_START = "2024-01-01"   # results used to build the ratings
BACKTEST_START = "2025-01-01"  # walk-forward backtest graded from here (2024 is the ratings' burn-in)
STEP_DAYS = 2                  # history is fetched every 2nd day: each date returns whole tournaments
HORIZON_DAYS = 4               # matches shown: scheduled in the next few days (draws are only known a day or two ahead)

# Elo: K shrinks as a player's match count grows (FiveThirtyEight's tennis Elo); the match chance blends overall and surface ratings.
ELO_START = 1500.0
SURFACE_WEIGHT = 0.5
# Average chance that the server wins a point, by tour and surface; the serve model starts here and splits it between the players.
SERVE_BASE = {("ATP", "Hard"): 0.645, ("ATP", "Clay"): 0.625, ("ATP", "Grass"): 0.665,
              ("WTA", "Hard"): 0.565, ("WTA", "Clay"): 0.555, ("WTA", "Grass"): 0.575}
