"""Time zones for the sheets. The bots keep game dates and their own clocks in Eastern time (the leagues' schedule time),
but every time a person reads on a sheet is shown in Central time (Texas)."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
LABEL = "CT"


def utc_to_ct(utc_iso: str) -> datetime:
    """An ISO UTC timestamp ('2026-11-26T18:30Z' or '+00:00') as an aware Central datetime."""
    return datetime.fromisoformat(str(utc_iso).replace("Z", "+00:00")).astimezone(CT)


def tip_label(utc_iso) -> str:
    """'Thu 1:30 PM' in Central time, or '' when there is no time."""
    if not isinstance(utc_iso, str) or not utc_iso:
        return ""
    return utc_to_ct(utc_iso).strftime("%a %-I:%M %p")


def et_naive_to_ct(values) -> pd.Series:
    """Naive Eastern 'YYYY-MM-DD HH:MM' values (how the bots store kickoffs) as Central 'YYYY-MM-DD HH:MM' text."""
    s = pd.to_datetime(pd.Series(values), errors="coerce")
    ct = s.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert(CT)
    return ct.dt.strftime("%Y-%m-%d %H:%M").fillna("")
