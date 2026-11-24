"""Shared settings for the NBA prototype (a sibling of nfl_predictor; nothing here touches the NFL bots)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW, PROCESSED, OUTPUT = DATA / "raw", DATA / "processed", DATA / "output"
for _d in (RAW, PROCESSED, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)

# ESPN season year = the year the season ends (2026-27 is 2027). Dates are US Eastern.
SEASONS = {2025: ("2024-10-22", "2025-04-14"), 2026: ("2025-10-21", "2026-04-13"),
           2027: ("2026-10-20", "2027-04-12")}
CURRENT_SEASON = int(os.environ.get("NBA_CURRENT_SEASON", 2027))
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
POLYMARKET_EVENTS = "https://gamma-api.polymarket.com/events"
POLYMARKET_SERIES = 10345  # NBA. (NHL 10346, MLB 3, WNBA 10105)

# Stats modelled, and the PrizePicks / Polymarket wording for each.
STATS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "tpm": "3-PT Made", "stl": "Steals",
         "blk": "Blocks", "tov": "Turnovers", "pra": "Pts+Rebs+Asts", "pr": "Pts+Rebs", "pa": "Pts+Asts",
         "ra": "Rebs+Asts", "stocks": "Blks+Stls"}
# Polymarket sportsMarketType -> stat key
POLYMARKET_PROPS = {"points": "pts", "rebounds": "reb", "assists": "ast", "threes": "tpm", "steals": "stl",
                    "blocks": "blk"}
COUNT_STATS = {"tpm", "stl", "blk", "tov", "stocks"}
MIN_ROTATION_MINUTES = 12  # only project players averaging at least this many minutes
