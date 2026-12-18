"""Every singles match from ESPN's tennis scoreboard. The full history is kept in the model memory (matches.csv.gz); each run
refetches the last 14 days (late results) and the next HORIZON_DAYS."""
import concurrent.futures as cf
import datetime as dt
import re
import time
import unicodedata

import pandas as pd
import requests

from config import ESPN, HISTORY_START, HORIZON_DAYS, MEMORY, STEP_DAYS

FILE = MEMORY / "matches.csv.gz"
COLS = ["id", "tour", "tournament", "major", "round", "date", "state", "status", "p1", "p2", "p1_id", "p2_id", "winner",
        "score", "g1", "g2", "s1", "s2", "tb"]

# Surface from the tournament name (ESPN does not give it). Anything not listed is hard court.
CLAY = ["roland garros", "french open", "madrid", "internazionali", "italian open", "rome", "monte-carlo", "monte carlo",
        "barcelona", "hamburg", "munich", "bmw open", "estoril", "geneva", "lyon", "bastad", "nordea", "gstaad", "kitzb", "umag",
        "croatia open", "houston", "u.s. men's clay", "us men's clay", "marrakech", "grand prix hassan", "buenos aires",
        "argentina open", "rio open", "rio de janeiro", "chile open", "santiago", "bucharest", "tiriac", "charleston",
        "credit one", "porsche tennis", "rabat", "morocco open", "strasbourg", "palermo", "prague", "bogota", "copa colsanitas",
        "parma", "iasi", "cordoba", "budapest", "hungarian", "bad gastein", "lausanne", "warsaw", "makarska", "cluj",
        "transylvania", "clay court", "mutua madrid", "swedish open", "generali open",
        "plava laguna", "auvergne", "catalonia", "conde de godo", "open parc", "grand prix de", "torneo", "tiriac open", "srpska",
        "banja luka", "belgrade open", "serbia open"]
GRASS = ["wimbledon", "queen's", "queens club", "cinch", "halle", "terra wortmann", "hertogenbosch", "libema", "rosmalen",
         "eastbourne", "mallorca", "berlin", "ecotrans", "bad homburg", "nottingham", "birmingham", "boss open", "stuttgart open",
         "newport", "hall of fame", "infosys hall", "rothesay"]


def _words(keys):
    # each key must start a word, so "halle" does not match inside "challenger" (stems such as "kitzb" still match)
    return re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + ")")


_GRASS, _CLAY = _words(GRASS), _words(CLAY)


def surface(tournament: str) -> str:
    t = unicodedata.normalize("NFKD", str(tournament)).encode("ascii", "ignore").decode().lower()
    if _GRASS.search(t):
        return "Grass"
    if _CLAY.search(t):
        return "Clay"
    return "Hard"


def day(d):
    for attempt in range(3):
        try:
            r = requests.get(f"{ESPN}?dates={d:%Y%m%d}", timeout=30)
            r.raise_for_status()
            return r.json().get("events", [])
        except Exception:
            time.sleep(1 + attempt)
    return None


def parse(e):
    out = []
    for g in e.get("groupings", []):
        name = (g.get("grouping") or {}).get("displayName", "")
        low = name.lower()
        if "singles" not in low or any(w in low for w in ("wheelchair", "quad", "boys", "girls", "junior", "legends", "mixed")):
            continue
        tour = "ATP" if low.startswith("men") else "WTA" if low.startswith("women") else None
        if not tour:
            continue
        for c in g.get("competitions", []):
            cs = sorted(c.get("competitors", []), key=lambda x: x.get("order", 9))
            if len(cs) != 2 or not all(x.get("athlete") for x in cs):
                continue
            st = (c.get("status") or {}).get("type") or {}
            if not c.get("id") or not st:
                continue  # malformed entry: skip it, keep the rest
            l1, l2 = cs[0].get("linescores") or [], cs[1].get("linescores") or []
            sets = list(zip([x.get("value") for x in l1], [x.get("value") for x in l2]))
            g1 = sum(int(a or 0) for a, _ in sets)
            g2 = sum(int(b or 0) for _, b in sets)
            s1 = sum(1 for a, b in sets if (a or 0) > (b or 0))
            s2 = sum(1 for a, b in sets if (b or 0) > (a or 0))
            winner = 1 if cs[0].get("winner") else 2 if cs[1].get("winner") else ""
            out.append(dict(id=str(c["id"]), tour=tour, tournament=e.get("name"), major=bool(e.get("major")),
                            round=(c.get("round") or {}).get("displayName", ""), date=c.get("date"), state=st.get("state"),
                            status=st.get("name"), p1=cs[0]["athlete"].get("displayName"), p2=cs[1]["athlete"].get("displayName"),
                            p1_id=str(cs[0].get("id")), p2_id=str(cs[1].get("id")), winner=winner,
                            score=" ".join(f"{int(a or 0)}-{int(b or 0)}" for a, b in sets), g1=g1, g2=g2, s1=s1, s2=s2,
                            tb=sum(1 for x in l1 if "tiebreak" in x)))
    return out


def collect():
    old = pd.read_csv(FILE, dtype={"id": str, "p1_id": str, "p2_id": str}) if FILE.exists() else pd.DataFrame(columns=COLS)
    today = dt.datetime.now(dt.timezone.utc).date()
    if len(old):
        days = [today - dt.timedelta(d) for d in range(-HORIZON_DAYS, 15)]
    else:
        start = dt.date.fromisoformat(HISTORY_START)
        days = [start + dt.timedelta(d) for d in range(0, (today - start).days, STEP_DAYS)]
        days += [today + dt.timedelta(d) for d in range(-14, HORIZON_DAYS + 1)]
    rows, failed = [], 0
    with cf.ThreadPoolExecutor(12) as ex:
        for evs in ex.map(day, sorted(set(days))):
            if evs is None:
                failed += 1
                continue
            for e in evs:
                rows += parse(e)
    new = pd.DataFrame(rows, columns=COLS).drop_duplicates("id", keep="last")
    allm = pd.concat([old[~old.id.isin(new.id)], new]).drop_duplicates("id", keep="last")
    allm = allm[allm.p1.notna() & allm.p2.notna()].sort_values(["date", "id"])
    allm.to_csv(FILE, index=False)
    print(f"Matches: {len(allm)} stored, {len(new)} fetched this run, {failed} days failed")
    return allm


if __name__ == "__main__":
    collect()
