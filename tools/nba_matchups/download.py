"""Download NBA defender matchup data (who guarded whom, for how long, and what the scorer did) from stats.nba.com.

stats.nba.com blocks cloud servers (this repo's GitHub Actions included), so this runs on your own computer, once:

    python3 tools/nba_matchups/download.py            # this season and last season, ~45 min; safe to stop and rerun
    python3 tools/nba_matchups/download.py --push     # then send the files to the nba-model-memory branch

It is paced (about one request every 1.5 seconds) so the site doesn't block you, saves as it goes, and skips games it
already has when rerun. It needs Python 3.9+ with requests and pandas (pip install requests pandas).

Output, one file per season in data/nba_matchups/ (and matchups/ on nba-model-memory after --push): one row per pair of
players who faced each other in a game. `player` is on `team` (the side the NBA lists them under), `opp_player` is the
opponent they were matched with, and the numbers are from that matchup (minutes, partial possessions, points, field goals,
threes, assists, turnovers, blocks, free throws, switches). The back-test works out which side was on offence.
"""
from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "nba_matchups"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com", "Accept": "application/json, text/plain, */*",
           "Accept-Language": "en-US,en;q=0.9", "x-nba-stats-origin": "stats", "x-nba-stats-token": "true"}
STATS = ["matchupMinutesSort", "partialPossessions", "playerPoints", "teamPoints", "matchupFieldGoalsMade",
         "matchupFieldGoalsAttempted", "matchupThreePointersMade", "matchupThreePointersAttempted", "matchupAssists",
         "matchupTurnovers", "matchupBlocks", "matchupFreeThrowsMade", "matchupFreeThrowsAttempted", "switchesOn",
         "helpBlocks", "shootingFouls"]
SAVE_EVERY = 25
GIVE_UP_AFTER = 8  # failures in a row: the site is blocking or down, so stop and keep what we have


def current_season() -> str:
    t = time.localtime()
    start = t.tm_year if t.tm_mon >= 10 else t.tm_year - 1
    return f"{start}-{str(start + 1)[2:]}"


def previous(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[2:]}"


def get(session, url, **params):
    for attempt in range(4):
        try:
            r = session.get(url, params=params, headers=HEADERS, timeout=45)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}", flush=True)
        except (requests.RequestException, ValueError) as e:
            print(f"  {e.__class__.__name__}", flush=True)
        time.sleep(5 * (attempt + 1) + random.random() * 3)
    return None


def games(session, season):
    """Finished regular-season, NBA Cup and playoff games: (game_id, date)."""
    out = {}
    for kind in ("Regular Season", "Playoffs"):
        j = get(session, "https://stats.nba.com/stats/leaguegamelog", Season=season, SeasonType=kind, LeagueID="00",
                PlayerOrTeam="T", Counter=0, Sorter="DATE", Direction="ASC")
        if not j:
            if kind == "Regular Season":
                sys.exit(f"Couldn't get the {season} game list from stats.nba.com. Check your internet connection and try "
                         "again in a few minutes; if it keeps failing, the site is blocking this network.")
            continue
        rs = j["resultSets"][0]
        cols = rs["headers"]
        for row in rs["rowSet"]:
            r = dict(zip(cols, row))
            out[r["GAME_ID"]] = r["GAME_DATE"]
        time.sleep(1.5)
    return sorted(out.items(), key=lambda x: (x[1], x[0]))


def rows(j, gid, date):
    m = j.get("boxScoreMatchups") or {}
    out = []
    for side in ("homeTeam", "awayTeam"):
        t = m.get(side) or {}
        for p in t.get("players") or []:
            for o in p.get("matchups") or []:
                s = o.get("statistics") or {}
                out.append({"game_id": gid, "date": date, "side": side, "team": t.get("teamTricode"),
                            "player_id": p.get("personId"), "player": f"{p.get('firstName', '')} {p.get('familyName', '')}".strip(),
                            "opp_player_id": o.get("personId"),
                            "opp_player": f"{o.get('firstName', '')} {o.get('familyName', '')}".strip(),
                            **{k: s.get(k) for k in STATS}})
    return out


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)


def download(seasons):
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for season in seasons:
        path = OUT / f"matchups_{season}.csv.gz"
        have = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame()
        done = set(have.game_id) if len(have) else set()
        todo = [(g, d) for g, d in games(session, season) if g not in done]
        print(f"{season}: {len(done)} games saved, {len(todo)} to download (about {len(todo) * 1.8 / 60:.0f} min)", flush=True)
        new, fails = [], 0
        for i, (gid, date) in enumerate(todo, 1):
            j = get(session, "https://stats.nba.com/stats/boxscorematchupsv3", GameID=gid)
            if j is None:
                fails += 1
                if fails >= GIVE_UP_AFTER:
                    print("Too many failures in a row: stopping. Rerun later; it picks up where it left off.")
                    break
                continue
            fails = 0
            new += rows(j, gid, date)
            if i % SAVE_EVERY == 0 or i == len(todo):
                have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
                save(have, path)
                new = []
                print(f"  {season}: {i}/{len(todo)} ({have.game_id.nunique()} games saved)", flush=True)
            time.sleep(1.2 + random.random() * 0.6)
        if new:
            have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
            save(have, path)
        if fails >= GIVE_UP_AFTER:
            return False
    return True


def push():
    """Commit data/nba_matchups/*.csv.gz to nba-model-memory under matchups/ (the bot's own files are left alone)."""
    files = sorted(OUT.glob("matchups_*.csv.gz"))
    if not files:
        sys.exit("Nothing to push: run without --push first.")
    git = lambda *a, cwd=ROOT: subprocess.run(["git", *a], cwd=cwd, check=True)
    tmp = Path(tempfile.mkdtemp()) / "memory"
    git("fetch", "origin", "nba-model-memory")
    git("worktree", "add", "--detach", str(tmp), "FETCH_HEAD")
    try:
        for attempt in range(3):
            (tmp / "matchups").mkdir(exist_ok=True)
            for f in files:
                shutil.copy2(f, tmp / "matchups" / f.name)
            git("add", "matchups", cwd=tmp)
            if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=tmp).returncode == 0:
                print("nba-model-memory already has these files.")
                return
            git("commit", "-qm", "NBA defender matchups (stats.nba.com, downloaded locally)", cwd=tmp)
            if subprocess.run(["git", "push", "origin", "HEAD:nba-model-memory"], cwd=tmp).returncode == 0:
                print("Pushed to nba-model-memory (matchups/). Tell Claude it's there.")
                return
            # the NBA bot pushed in between: start again from its latest commit
            git("fetch", "origin", "nba-model-memory", cwd=tmp)
            git("reset", "-q", "--hard", "FETCH_HEAD", cwd=tmp)
        sys.exit("Push failed three times; try --push again in a few minutes.")
    finally:
        git("worktree", "remove", "--force", str(tmp))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="*", help="e.g. 2026-27 2025-26 (default: this season and last season)")
    ap.add_argument("--push", action="store_true", help="send the downloaded files to the nba-model-memory branch")
    a = ap.parse_args()
    if a.push:
        return push()
    seasons = a.seasons or [current_season(), previous(current_season())]
    ok = download(seasons)
    print("Done." if ok else "Stopped early.", "Files:", ", ".join(p.name for p in sorted(OUT.glob("matchups_*.csv.gz"))))
    if ok:
        print("Next: python3 tools/nba_matchups/download.py --push")


if __name__ == "__main__":
    main()
