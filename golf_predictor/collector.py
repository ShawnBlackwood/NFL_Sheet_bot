"""Every round of every stroke-play event on the configured tours from ESPN, one row per player per round (rounds.csv.gz), plus the
field of upcoming events (field.csv.gz). Each run refetches the last 14 days and the next HORIZON_DAYS."""
import concurrent.futures as cf
import datetime as dt
import time

import pandas as pd
import requests

from config import ESPN, HISTORY_START, HORIZON_DAYS, MEMORY, STEP_DAYS, TOURS

ROUNDS = MEMORY / "rounds.csv.gz"
EVENTS = MEMORY / "events.csv.gz"
RCOLS = ["event_id", "tour", "event", "start", "player", "player_id", "round", "strokes", "to_par_total", "position", "status"]
ECOLS = ["event_id", "tour", "event", "start", "end", "state", "players", "field"]


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(1 + attempt)
    return None


def parse(tour, e):
    rounds, ev = [], None
    for c in e.get("competitions", [])[:1]:
        comps = c.get("competitors", [])
        if not comps or comps[0].get("type") not in (None, "athlete"):
            return [], None   # team events (Zurich, ...) are left out
        st = (e.get("status") or {}).get("type", {}).get("state")
        names = []
        for x in comps:
            a = x.get("athlete") or {}
            name = a.get("displayName")
            if not name:
                continue
            names.append(name)
            pos = ((x.get("status") or {}).get("position") or {}).get("displayName") or x.get("order")
            status = ((x.get("status") or {}).get("type") or {}).get("name", "")
            for ls in x.get("linescores") or []:
                v, per = ls.get("value"), ls.get("period")
                holes = len(ls.get("linescores") or [])
                if v and per and 1 <= per <= 4 and 55 <= v <= 95 and holes in (0, 18):
                    rounds.append(dict(event_id=str(e["id"]), tour=tour, event=e.get("name"), start=e.get("date"), player=name,
                                       player_id=str(x.get("id")), round=int(per), strokes=float(v), to_par_total=x.get("score"),
                                       position=pos, status=status))
        ev = dict(event_id=str(e["id"]), tour=tour, event=e.get("name"), start=e.get("date"), end=e.get("endDate"), state=st,
                  players=len(names), field="|".join(names))
    return rounds, ev


def collect():
    old_r = pd.read_csv(ROUNDS, dtype={"event_id": str, "player_id": str}) if ROUNDS.exists() else pd.DataFrame(columns=RCOLS)
    old_e = pd.read_csv(EVENTS, dtype={"event_id": str}) if EVENTS.exists() else pd.DataFrame(columns=ECOLS)
    today = dt.datetime.now(dt.timezone.utc).date()
    start = today - dt.timedelta(days=14) if len(old_e) else dt.date.fromisoformat(HISTORY_START)
    days = [start + dt.timedelta(d) for d in range(0, (today - start).days + HORIZON_DAYS + 1, STEP_DAYS)] + [today]
    jobs = [(t, d) for t in TOURS for d in sorted(set(days))]
    rows, evs = [], {}
    with cf.ThreadPoolExecutor(12) as ex:
        for (t, d), j in zip(jobs, ex.map(lambda a: get(f"{ESPN}/{a[0]}/scoreboard?dates={a[1]:%Y%m%d}"), jobs)):
            for e in (j or {}).get("events", []):
                r, ev = parse(t, e)
                if ev:
                    evs[ev["event_id"]] = ev
                    rows += r
    new_e = pd.DataFrame(list(evs.values()), columns=ECOLS)
    new_r = pd.DataFrame(rows, columns=RCOLS).drop_duplicates(["event_id", "player", "round"], keep="last")
    allr = pd.concat([old_r[~old_r.event_id.isin(new_e.event_id)], new_r]).sort_values(["start", "event_id", "round"])
    alle = pd.concat([old_e[~old_e.event_id.isin(new_e.event_id)], new_e]).sort_values("start")
    allr.to_csv(ROUNDS, index=False)
    alle.to_csv(EVENTS, index=False)
    print(f"Golf: {len(alle)} events, {len(allr)} player-rounds stored")
    return allr, alle


if __name__ == "__main__":
    collect()
