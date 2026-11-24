"""Shared settings for the NFL matchup predictor bots."""
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # the shared `core` package lives at the repository root
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUT = DATA / "output"
MEMORY = Path(os.environ.get("NFL_MEMORY_DIR", DATA / "memory"))  # persistent learning state
for _d in (RAW, PROCESSED, OUTPUT, MEMORY):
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
    "snap_counts": (f"{NFLVERSE}/snap_counts/snap_counts_{{season}}.csv", True),
    "players": (f"{NFLVERSE}/players/players.csv", False),
}
POLYMARKET_EVENTS = "https://gamma-api.polymarket.com/events"
# Only compare against Polymarket markets with at least this much liquidity (USD);
# thin markets show placeholder 50/50 prices that are not real.
POLYMARKET_MIN_LIQUIDITY = float(os.environ.get("POLYMARKET_MIN_LIQUIDITY", 2000))

SKILL_POSITIONS = ["QB", "RB", "WR", "TE"]

# Google Sheets output (optional — an .xlsx file is always written too).
SPREADSHEET_ID = os.environ.get("NFL_SPREADSHEET_ID", "")
GOOGLE_CREDS_JSON = os.environ.get("GOOGLE_CREDS_JSON", "")

# Prop stat label (PrizePicks / sheet wording) -> column in the compiled player data.
STAT_COLUMNS = {
    "Pass Yards": "passing_yards", "Pass TDs": "passing_tds", "Pass Attempts": "attempts",
    "Pass Completions": "completions", "Interceptions": "passing_interceptions", "Pass+Rush Yds": "pass_rush_yards",
    "Rush Yards": "rushing_yards", "Rush Attempts": "carries", "Receptions": "receptions",
    "Receiving Yards": "receiving_yards", "Targets": "targets", "Rush+Rec Yds": "rush_rec_yards",
    "Rush+Rec TDs": "total_tds", "Fantasy Score": "fantasy_pp",
}

# ------------------------------------------------------------------ Picker bot
# Payout tables, stakes, risk grades and the simulated bankroll are shared by every sport: see core/slips.py.
from core.slips import (MAX_OPEN_EXPOSURE, PICKER_BANKROLL, PP_FLEX, PP_POWER, PRIZEPICKS_BREAKEVEN,  # noqa: E402,F401
                        RISK_GREEN_MIN, RISK_YELLOW_MIN, STAKE_PCT, UD_INSURED, UD_STANDARD)
