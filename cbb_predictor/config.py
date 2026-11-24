"""College basketball (men's CBB and women's WCBB): team-level only. Winner, spread and total, for the full game and for its
halves (CBB) or quarters and halves (WCBB). Shares the repo-level `core` with the other sports."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
RAW, PROCESSED, OUTPUT = DATA / "raw", DATA / "processed", DATA / "output"
for _d in (RAW, PROCESSED, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball"
LEAGUES = {
    "cbb": {"label": "CBB", "name": "Men's college basketball", "espn": "mens-college-basketball", "periods": 2,
            "segments": ["1st Half", "2nd Half", "Full Game"], "series": 10470},
    "wcbb": {"label": "WCBB", "name": "Women's college basketball", "espn": "womens-college-basketball", "periods": 4,
             "segments": ["Q1", "Q2", "Q3", "Q4", "1st Half", "2nd Half", "Full Game"], "series": 10471},
}
SEASONS = {2025: ("2024-11-04", "2025-04-08"), 2026: ("2025-11-03", "2026-04-07"), 2027: ("2026-11-02", "2027-04-06")}
CURRENT_SEASON = int(os.environ.get("CBB_CURRENT_SEASON", 2027))
MEMORY = Path(os.environ.get("CBB_MEMORY_DIR", DATA / "memory"))
MEMORY.mkdir(parents=True, exist_ok=True)
SPREADSHEET_ID = os.environ.get("CBB_SPREADSHEET_ID", "")
HORIZON_DAYS = 3
