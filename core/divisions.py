"""Accuracy split by conference and division (pro leagues) or by conference tier and conference (college basketball).

Each bot hands `table` a frame of graded predictions with the teams involved and a 0/1 'right' column per measure; a prediction counts
once for every group one of its teams belongs to (a game between two divisions counts in both; a game inside one division once)."""
import json
import time
import urllib.request

import numpy as np
import pandas as pd

NBA = {  # ESPN abbreviations
    "East": {"Atlantic": ["BOS", "BKN", "NY", "PHI", "TOR"], "Central": ["CHI", "CLE", "DET", "IND", "MIL"],
             "Southeast": ["ATL", "CHA", "MIA", "ORL", "WSH"]},
    "West": {"Northwest": ["DEN", "MIN", "OKC", "POR", "UTAH"], "Pacific": ["GS", "LAC", "LAL", "PHX", "SAC"],
             "Southwest": ["DAL", "HOU", "MEM", "NO", "SA"]},
}
NHL = {  # NHL API abbreviations
    "Eastern": {"Atlantic": ["BOS", "BUF", "DET", "FLA", "MTL", "OTT", "TBL", "TOR"],
                "Metropolitan": ["CAR", "CBJ", "NJD", "NYI", "NYR", "PHI", "PIT", "WSH"]},
    "Western": {"Central": ["CHI", "COL", "DAL", "MIN", "NSH", "STL", "UTA", "WPG"],
                "Pacific": ["ANA", "CGY", "EDM", "LAK", "SJS", "SEA", "VAN", "VGK"]},
}
NFL = {  # nflverse abbreviations
    "AFC": {"AFC East": ["BUF", "MIA", "NE", "NYJ"], "AFC North": ["BAL", "CIN", "CLE", "PIT"],
            "AFC South": ["HOU", "IND", "JAX", "TEN"], "AFC West": ["DEN", "KC", "LV", "LAC"]},
    "NFC": {"NFC East": ["DAL", "NYG", "PHI", "WAS"], "NFC North": ["CHI", "DET", "GB", "MIN"],
            "NFC South": ["ATL", "CAR", "NO", "TB"], "NFC West": ["ARI", "LA", "SF", "SEA"]},
}

# College basketball conferences grouped by their football tier (FBS Power / FBS Group of 5 / FCS and non-football).
# The Big East has no FBS football but is a power conference in basketball, so it sits with the Power conferences.
POWER = ["Atlantic Coast Conference", "Big Ten Conference", "Big 12 Conference", "Southeastern Conference", "Big East Conference"]
GROUP_OF_5 = ["American Conference", "Mountain West Conference", "Sun Belt Conference", "Mid-American Conference", "Conference USA",
              "Pac-12 Conference"]
TIER_FBS_POWER, TIER_G5, TIER_FCS = "FBS · Power conferences", "FBS · Group of 5", "FCS & other Division I"


def pro_groups(league: dict):
    """team -> [conference, division] labels."""
    out = {}
    for conf, divs in league.items():
        for div, teams in divs.items():
            for t in teams:
                out[t] = [("Conference", conf), ("Division", div)]
    return out


def tier(conference: str) -> str:
    return TIER_FBS_POWER if conference in POWER else TIER_G5 if conference in GROUP_OF_5 else TIER_FCS


def college_conferences(espn_league: str, season: int) -> dict:
    """ESPN team display name -> conference name, from the Division I standings."""
    url = f"https://site.web.api.espn.com/apis/v2/sports/basketball/{espn_league}/standings?group=50&season={season}"
    for attempt in range(3):
        try:
            d = json.load(urllib.request.urlopen(url, timeout=30))
            return {e["team"]["displayName"]: c["name"] for c in d.get("children", [])
                    for e in c.get("standings", {}).get("entries", [])}
        except Exception:
            time.sleep(2 + attempt)
    return {}


def college_groups(conf_of: dict):
    """team -> [tier (and FBS overall), conference] labels."""
    out = {}
    for team, conf in conf_of.items():
        t = tier(conf)
        labels = [("Tier", t)]
        if t != TIER_FCS:
            labels.append(("Tier", "FBS · all"))
        labels.append(("Conference", conf.replace(" Conference", "")))
        out[team] = labels
    return out


def table(df, team_cols, measures, groups, extra_cols=None, min_graded=1):
    """df: graded predictions; team_cols: columns holding team names; measures: {label: (right_col, prob_col or None)}.
    Returns one row per measure and group: Level, Group, Measure, Graded, Right %, (Avg Chance %)."""
    rows = []
    for label, (right, prob) in measures.items():
        d = df[df[right].notna()]
        if d.empty:
            continue
        members = []
        for idx, r in d[team_cols].iterrows():
            seen = set()
            for t in r.values:
                for g in groups.get(t, []):
                    if g not in seen:
                        seen.add(g)
                        members.append((idx, *g))
        if not members:
            continue
        m = pd.DataFrame(members, columns=["idx", "Level", "Group"])
        m = m.join(d[[right] + ([prob] if prob else [])], on="idx")
        for (lvl, grp), x in m.groupby(["Level", "Group"], sort=False):
            if len(x) < min_graded:
                continue
            row = {"Level": lvl, "Group": grp, "Measure": label, "Graded": len(x),
                   "Right %": round(100 * float(x[right].astype(float).mean()), 1)}
            if prob:
                row["Avg Chance %"] = round(100 * float(x[prob].astype(float).mean()), 1)
            rows.append(row)
    if not rows:
        return pd.DataFrame({"Note": ["Nothing graded yet for this split."]})
    out = pd.DataFrame(rows)
    order = {"Tier": 0, "Conference": 1, "Division": 2}
    tiers = {TIER_FBS_POWER: 0, TIER_G5: 1, "FBS · all": 2, TIER_FCS: 3}
    out["_o"] = out.Level.map(order).fillna(3)
    out["_t"] = out.Group.map(tiers).fillna(9)
    out = out.sort_values(["Measure", "_o", "_t", "Group"], kind="stable").drop(columns=["_o", "_t"])
    out.insert(0, "Measure", out.pop("Measure"))
    return out.reset_index(drop=True)
