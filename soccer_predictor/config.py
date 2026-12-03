"""Soccer: team-level goals model for the top European leagues, the Championship and Liga MX. Spreads (goal lines) and team totals.
Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
OUTPUT = DATA / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)
MEMORY = Path(os.environ.get("SOCCER_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("SOCCER_SPREADSHEET_ID", "")

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer"
# ESPN league code -> sheet tab name (one tab per league, in this order)
LEAGUES = {
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
    "eng.2": "Championship",
    "ned.1": "Eredivisie",
    "por.1": "Primeira Liga",
    "mex.1": "Liga MX",
    "usa.1": "MLS",
}
HISTORY_START = "2025-07-01"   # results used to rate the teams (recent games count more)
HALF_LIFE_DAYS = 150           # a result this many days old counts half as much as today's
RIDGE = 0.004                  # pulls teams with few games towards average
SHRINK = 0.15                  # pulls each expected-goals figure 15% (on the log scale) towards the league average: the raw model was overconfident
HORIZON_DAYS = 7               # matches shown: the next week
