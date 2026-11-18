"""Shared settings for the NFL matchup predictor bots."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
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

# PrizePicks per-leg break-even win rates (from their standard payout tables).
PRIZEPICKS_BREAKEVEN = {"2-pick Power (3x)": 0.577, "3-pick Power (5x)": 0.585,
                        "5-pick Flex": 0.542, "6-pick Flex": 0.542}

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
# Simulated starting balance for each platform account (clamped to $50-$100).
PICKER_BANKROLL = float(min(max(float(os.environ.get("PICKER_BANKROLL", 100)), 50), 100))
# PrizePicks standard payout multipliers (vary by state and over time; update here if yours differ).
PP_POWER = {2: 3.0, 3: 5.0, 4: 10.0, 5: 20.0, 6: 37.5}
PP_FLEX = {3: {3: 2.25, 2: 1.25}, 4: {4: 5.0, 3: 1.5}, 5: {5: 10.0, 4: 2.0, 3: 0.4}, 6: {6: 25.0, 5: 2.0, 4: 0.4}}
# Risk grade from the chance a slip returns more than its stake.
RISK_GREEN_MIN, RISK_YELLOW_MIN = 0.45, 0.25
STAKE_PCT = {"Green": 0.05, "Yellow": 0.03, "Red": 0.015}
MAX_OPEN_EXPOSURE = 0.25  # never more than 25% of the balance riding at once
# Underdog Fantasy pick'em multipliers (standard published payouts; Underdog also adjusts some
# individual picks up or down, which can't be modelled here, so treat results as approximate).
UD_STANDARD = {2: 3.0, 3: 6.0, 4: 10.0, 5: 20.0, 6: 40.0}
UD_INSURED = {3: {3: 3.0, 2: 1.0}, 4: {4: 6.0, 3: 1.5}, 5: {5: 10.0, 4: 2.5}, 6: {6: 25.0, 5: 2.6}}
