"""Combat sports: UFC and PFL fights from ESPN's MMA scoreboard. Fighter Elo for the winner, plus a finish model (does the fight go
the distance, and how long does it last) for the method and round markets. Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
OUTPUT = DATA / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)
MEMORY = Path(os.environ.get("COMBAT_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("COMBAT_SPREADSHEET_ID", "")

ESPN = "https://site.api.espn.com/apis/site/v2/sports/mma"
LEAGUES = {"ufc": "UFC", "pfl": "PFL"}
FIRST_YEAR = 2016
BACKTEST_START = "2024-01-01"
HORIZON_DAYS = 21

ELO_START = 1500.0
ELO_K = 64.0                  # big moves: fighters fight 2-3 times a year
ELO_K_NEW = 1.6               # extra K multiplier for a fighter's first 3 fights
FINISH_PRIOR = 8              # fights of class-average finish rate blended into each fighter's own
ROUND_SECONDS = 300
