"""Shared settings for the NHL bot (a sibling of nfl_predictor / nba_predictor; shares the repo-level `core`)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # the shared `core` package lives at the repository root
DATA = ROOT / "data"
RAW, PROCESSED, OUTPUT = DATA / "raw", DATA / "processed", DATA / "output"
for _d in (RAW, PROCESSED, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)

# Season = the year it ends (2026-27 is 2027). Regular-season date windows, US Eastern.
SEASONS = {2025: ("2024-10-04", "2025-04-17"), 2026: ("2025-10-07", "2026-04-16"),
           2027: ("2026-10-06", "2027-04-17")}
CURRENT_SEASON = int(os.environ.get("NHL_CURRENT_SEASON", 2027))
API = "https://api-web.nhle.com/v1"

# Player stats modelled (PrizePicks / Underdog wording). Everything is a small count.
STATS = {"sog": "Shots on Goal", "pts": "Points", "goals": "Goals", "ast": "Assists", "hits": "Hits",
         "blk": "Blocked Shots", "saves": "Goalie Saves"}
GOALIE_STATS = {"saves"}
COUNT_STATS = set(STATS)
MIN_TOI = 10.0  # skaters averaging at least this many minutes are projected

MEMORY = Path(os.environ.get("NHL_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("NHL_SPREADSHEET_ID", "")
