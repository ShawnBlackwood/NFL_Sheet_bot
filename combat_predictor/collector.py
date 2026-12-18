"""Every fight on every UFC and PFL card from ESPN, one request per league per year (fights.csv.gz). Each run refetches the current
and next year."""
import datetime as dt
import time

import pandas as pd
import requests

from config import ESPN, FIRST_YEAR, LEAGUES, MEMORY

FILE = MEMORY / "fights.csv.gz"
COLS = ["id", "league", "event", "event_id", "date", "state", "status", "weight_class", "rounds_sched", "f1", "f2", "f1_id", "f2_id",
        "winner", "end_round", "end_clock", "card_order"]


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=40)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(1 + attempt)
    return None


def parse(league, e):
    out = []
    comps = e.get("competitions", [])
    for k, c in enumerate(comps):
        cs = sorted(c.get("competitors", []), key=lambda x: x.get("order", 9))
        if len(cs) != 2 or not all(x.get("athlete") for x in cs):
            continue
        st = c.get("status") or {}
        typ = st.get("type") or {}
        w = 1 if cs[0].get("winner") else 2 if cs[1].get("winner") else ""
        out.append(dict(id=str(c["id"]), league=LEAGUES[league], event=e.get("name"), event_id=str(e["id"]), date=c.get("date") or e.get("date"),
                        state=typ.get("state"), status=typ.get("name"), weight_class=(c.get("type") or {}).get("abbreviation", ""),
                        rounds_sched=((c.get("format") or {}).get("regulation") or {}).get("periods"),
                        f1=cs[0]["athlete"].get("displayName"), f2=cs[1]["athlete"].get("displayName"),
                        f1_id=str(cs[0].get("id")), f2_id=str(cs[1].get("id")), winner=w, end_round=st.get("period"),
                        end_clock=st.get("clock"), card_order=len(comps) - k))   # 1 = main event (ESPN lists prelims first)
    return out


def collect():
    old = pd.read_csv(FILE, dtype={"id": str, "event_id": str}) if FILE.exists() else pd.DataFrame(columns=COLS)
    this = dt.date.today().year
    years = [this - 1, this, this + 1] if len(old) else list(range(FIRST_YEAR, this + 2))
    rows = []
    for lg in LEAGUES:
        for y in years:
            j = get(f"{ESPN}/{lg}/scoreboard?dates={y}")
            for e in (j or {}).get("events", []):
                rows += parse(lg, e)
    new = pd.DataFrame(rows, columns=COLS).drop_duplicates("id", keep="last")
    allf = pd.concat([old[~old.id.isin(new.id)], new]).drop_duplicates("id", keep="last").sort_values(["date", "card_order"])
    allf.to_csv(FILE, index=False)
    print(f"Fights: {len(allf)} stored, {len(new)} fetched this run")
    return allf


if __name__ == "__main__":
    collect()
