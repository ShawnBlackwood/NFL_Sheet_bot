"""Builds the App Lines Board data files from the bots' memory branches.

lines.json: one row per player and stat on an upcoming NBA or NFL slate, with every app's line side by side (PrizePicks,
  Underdog, Pick6, and ParlayPlay for comparison only), the bot's lean on the best line from an app the user plays, its chance,
  verdict and context (projection, recent form, matchup, injury).
record.json: how the bot's lean on app lines has done once graded, by sport, app and stat (NBA, NFL, NHL book_prop_log).
Run from anywhere: python3 tools/app_board.py <out dir>. Reads nba/nfl/nhl-model-memory of the NFL_Sheet_bot clone."""
import io
import json
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

REPO = str(pathlib.Path(__file__).resolve().parents[1])
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
APPS = ["PrizePicks", "Underdog", "DraftKings Pick6", "ParlayPlay"]
SHORT = {"PrizePicks": "PrizePicks", "Underdog": "Underdog", "DraftKings Pick6": "Pick6", "ParlayPlay": "ParlayPlay"}
COMPARE_ONLY = {"ParlayPlay"}  # shown for comparison, never the recommended line (as core.oddsapi.COMPARE_ONLY)
ORDER = {"PrizePicks": 0, "Underdog": 1, "DraftKings Pick6": 2}
STAT_NAME = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Threes", "goals": "Goals", "sog": "Shots on goal",
             "blk": "Blocked shots", "saves": "Saves", "pra": "Pts+Reb+Ast"}
BREAK_EVEN = 54.2  # 6-pick Flex break-even per leg, %
FETCHED = set()


def mem(bot, name):
    if bot not in FETCHED:
        subprocess.run(["git", "-C", REPO, "fetch", "-q", "origin", f"{bot}-model-memory:refs/remotes/origin/{bot}-model-memory"],
                       check=False)  # a missing branch: the show below finds nothing and that sport is skipped
        FETCHED.add(bot)
    r = subprocess.run(["git", "-C", REPO, "show", f"origin/{bot}-model-memory:{name}"], capture_output=True)
    if r.returncode or not r.stdout:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(r.stdout), compression="gzip", low_memory=False)


def num(x, nd=1):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def txt(*values):
    """The first value that is not blank or missing, as text ('' when none is)."""
    for v in values:
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() not in ("", "nan"):
            return str(v)
    return ""


def cell(r):
    return f"{r.Lean[0]} {float(r.Line):g} · {float(r['Chance %']):.0f}%"


def best_of(rows, b):
    """An app can post more than one line for a prop: show the one the pick uses, else that app's best chance."""
    same = rows[(rows.Line == b.Line) & (rows.Lean == b.Lean)]
    return (same if len(same) else rows.sort_values("Chance %", ascending=False)).iloc[0]


now = pd.Timestamp.now(tz="UTC")
rows = []
for sport, bot in (("NBA", "nba"), ("NFL", "nfl")):
    a = mem(bot, "app_lines.csv.gz")
    if not len(a) or "_tip" not in a:
        continue
    a["_t"] = pd.to_datetime(a._tip, utc=True, errors="coerce")
    a = a[a._t > now - pd.Timedelta(hours=3)]  # today's and upcoming games (a game just started stays a few hours)
    last_avg, last_hit = ("Last 10 avg", "Last 10 over line") if sport == "NBA" else ("Last 8 avg", "Last 8 over line")
    matchup = "Defence vs role" if sport == "NBA" else "Defence vs position"
    blank = a[["_gid", "Player", "_stat"]].isna().any(axis=1)
    if blank.any():
        print(f"{sport}: {int(blank.sum())} app lines skipped (no game, player or stat)")
    for (gid, player, st), g in a.groupby(["_gid", "Player", "_stat"], sort=False):
        g = g.assign(_o=g.App.map(ORDER).fillna(3))
        played = g[~g.App.isin(COMPARE_ONLY)].sort_values(["Chance %", "_o"], ascending=[False, True])
        b = (played if len(played) else g.sort_values("Chance %", ascending=False)).iloc[0]
        same = played[(played.Line == b.Line) & (played.Lean == b.Lean)].App.map(SHORT).tolist()
        cmp_ = g[g.App.isin(COMPARE_ONLY)]
        # ParlayPlay is only worth a note when it posts a different, easier line (a point or more of chance)
        cmp_better = bool(len(played) and len(cmp_) and ((cmp_.Line != b.Line) & (cmp_["Chance %"] >= b["Chance %"] + 1.0)).any())
        lines = {SHORT[app]: (cell(best_of(g[g.App == app], b)) if (g.App == app).any() else "") for app in APPS}
        diff = len({(float(r.Line), r.Lean) for r in (best_of(played[played.App == x], b) for x in played.App.unique())}) > 1
        tip = b._t.tz_convert("America/Chicago")
        rows.append({
            "sport": sport, "game": " · ".join(sorted([str(b.Team), str(b.Opp)])), "tip": b._t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tip_ct": tip.strftime("%a %-I:%M %p"), "player": player, "team": b.Team, "opp": b.Opp,
            "pos": str(b.get("Pos", "")) if pd.notna(b.get("Pos", None)) else "", "stat": b.Stat,
            "pick": f"{b.Lean} {float(b.Line):g}", "lean": b.Lean, "line": float(b.Line),
            "best_app": ", ".join(same) if len(played) else "ParlayPlay only", "chance": num(b["Chance %"]),
            "edge": num(b["Chance %"] - BREAK_EVEN), "verdict": b.Verdict if len(played) else "ParlayPlay only",
            "projection": num(b.Projection), "gap": num((b.Projection - b.Line) * (1 if b.Lean == "Over" else -1)),
            **lines, "lines_differ": "Yes" if diff else "No", "parlayplay_better": "Yes" if cmp_better else "No",
            "last_avg": num(b.get(last_avg)), "last_hit": txt(b.get(last_hit)),
            "vs_opp_avg": num(b.get("Vs opp avg")), "matchup": txt(b.get(matchup)),
            "injury": txt(b.get("Injury"), b.get("Injury factor")),
        })
lines = pd.DataFrame(rows)
if len(lines):
    lines = lines.sort_values(["tip", "chance"], ascending=[True, False])

rec = []
for sport, bot in (("NBA", "nba"), ("NFL", "nfl"), ("NHL", "nhl")):
    b = mem(bot, "book_prop_log.csv.gz")
    if not len(b):
        continue
    b = b[b.result.isin(["OVER", "UNDER"]) & pd.to_numeric(b.p_over, errors="coerce").notna()].copy()  # no chance logged: no pick to grade
    if not len(b):
        continue
    b["right"] = (b.p_over.astype(float) > 0.5) == (b.result == "OVER")
    b["app"] = b.book.map(SHORT).fillna(b.book)
    b["stat"] = b.stat.astype(str).map(lambda x: STAT_NAME.get(x, x))
    for (app, stat), d in list(b.groupby(["app", "stat"])) + [((app, "All stats"), d) for app, d in b.groupby("app")]:
        rec.append({"sport": sport, "app": app, "stat": stat, "graded": int(len(d)), "right_pct": num(100 * d.right.mean()),
                    "vs_break_even": num(100 * d.right.mean() - BREAK_EVEN)})
record = pd.DataFrame(rec, columns=["sport", "app", "stat", "graded", "right_pct", "vs_break_even"])

code = pathlib.Path(__file__).read_text()
built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
meta = [{"label": "app_board.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "app_lines.csv.gz and book_prop_log.csv.gz on the nba/nfl/nhl-model-memory branches"},
        {"label": "Built", "value": built}]
clean = lambda df: df.astype(object).where(df.notna(), None).to_dict("records")  # noqa: E731
(OUT / "lines.json").write_text(json.dumps({"rows": clean(lines), "meta": meta}))
(OUT / "record.json").write_text(json.dumps({"rows": clean(record), "meta": meta}))
print(f"lines.json: {len(lines)} props ({lines.sport.value_counts().to_dict() if len(lines) else {}}); record.json: {len(record)} rows")
