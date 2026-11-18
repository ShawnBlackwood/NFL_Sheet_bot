"""Shared settings for the NFL matchup predictor bots."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUT = DATA / "output"
for _d in (RAW, PROCESSED, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)


def current_season(today: date | None = None) -> int:
    """NFL season year: games played Jan-Jul belong to the previous season."""
    today = today or date.today()
    return today.year if today.month >= 8 else today.year - 1


CURRENT_SEASON = int(os.environ.get("NFL_CURRENT_SEASON", current_season()))
HISTORY_YEARS = int(os.environ.get("NFL_HISTORY_YEARS", 3))
# The last 3 completed seasons plus the season in progress.
SEASONS = list(range(CURRENT_SEASON - HISTORY_YEARS, CURRENT_SEASON + 1))

# nflverse publishes free, structured NFL data that is refreshed nightly in season.
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
SOURCES = {
    # name: (url template, per_season)
    "schedules": (f"{NFLVERSE}/schedules/games.csv", False),
    "player_week": (f"{NFLVERSE}/stats_player/stats_player_week_{{season}}.csv", True),
    "team_week": (f"{NFLVERSE}/stats_team/stats_team_week_{{season}}.csv", True),
    "injuries": (f"{NFLVERSE}/injuries/injuries_{{season}}.csv", True),
}

SKILL_POSITIONS = ["QB", "RB", "WR", "TE"]

# Google Sheets output (optional — an .xlsx file is always written too).
SPREADSHEET_ID = os.environ.get("NFL_SPREADSHEET_ID", "")
GOOGLE_CREDS_JSON = os.environ.get("GOOGLE_CREDS_JSON", "")
