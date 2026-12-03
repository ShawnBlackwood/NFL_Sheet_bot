"""Every match in the configured leagues from ESPN's public scoreboard, one request per league and day. The full history is kept in the
model memory (matches.csv.gz); each run refetches only the last 10 days (late results, postponements) and the next HORIZON_DAYS."""
import concurrent.futures as cf
import datetime as dt
import time

import pandas as pd
import requests

from config import ESPN, HISTORY_START, HORIZON_DAYS, LEAGUES, MEMORY

FILE = MEMORY / "matches.csv.gz"
COLS = ["league", "id", "date", "state", "completed", "status", "home", "away", "hs", "as_", "ou", "details", "dml"]


def day(league, d):
    url = f"{ESPN}/{league}/scoreboard?dates={d:%Y%m%d}"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            return r.json().get("events", [])
        except Exception:
            time.sleep(1 + attempt)
    return None


def parse(league, e):
    c = e["competitions"][0]
    t = {x["homeAway"]: x for x in c["competitors"]}
    o = ((c.get("odds") or [{}])[0]) or {}
    st = e["status"]["type"]
    return dict(league=league, id=str(e["id"]), date=e["date"], state=st.get("state"), completed=bool(st.get("completed")),
                status=st.get("name"), home=t["home"]["team"]["displayName"], away=t["away"]["team"]["displayName"],
                hs=t["home"].get("score"), as_=t["away"].get("score"), ou=o.get("overUnder"), details=o.get("details"),
                dml=(o.get("drawOdds") or {}).get("moneyLine"))


def collect():
    old = pd.read_csv(FILE, dtype={"id": str}) if FILE.exists() else pd.DataFrame(columns=COLS)
    today = dt.datetime.now(dt.timezone.utc).date()
    start = today - dt.timedelta(days=10) if len(old) else dt.date.fromisoformat(HISTORY_START)
    days = [start + dt.timedelta(d) for d in range((today - start).days + HORIZON_DAYS + 1)]
    jobs = [(lg, d) for lg in LEAGUES for d in days]
    rows, failed = [], set()
    with cf.ThreadPoolExecutor(16) as ex:
        for (lg, d), evs in zip(jobs, ex.map(lambda a: day(*a), jobs)):
            if evs is None:
                failed.add((lg, d))
                continue
            rows += [parse(lg, e) for e in evs]
    new = pd.DataFrame(rows, columns=COLS)
    # keep old rows unless this run fetched a fresher copy; drop future fixtures that vanished from a day we fetched successfully
    fetched_days = {(lg, d.isoformat()) for lg, d in jobs if (lg, d) not in failed}
    old_day = old.date.astype(str).str[:10]
    stale = old.id.isin(new.id) | ((old.state == "pre") & pd.Series([(lg, dd) in fetched_days for lg, dd in zip(old.league, old_day)], index=old.index, dtype=bool))
    allm = pd.concat([old[~stale], new]).drop_duplicates("id", keep="last").sort_values("date")
    allm.to_csv(FILE, index=False)
    print(f"Matches: {len(allm)} stored, {len(new)} fetched this run, {len(failed)} league-days failed")
    return allm


if __name__ == "__main__":
    collect()
