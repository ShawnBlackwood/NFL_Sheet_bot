"""Suggested Picks: player-prop picks the bot makes, stores, and grades from final stats.

For every player and stat in this week's projections the bot needs a line to pick against:
  * Polymarket's line, when its order book shows where the market is centred: the ladder
    rung whose (smoothed) price is closest to 50/50; otherwise
  * a reference line: the player's median over his last 6 games, rounded to the half point
    (roughly how books open a line).
A pick is made only when the model's lean clears the PrizePicks 2-pick Power break-even plus
the safety margin the learner keeps updating, and never where the model disagrees with a
real market price by more than MAX_TRUSTED_EDGE (that is far more often a model miss).

Picks are stored in memory before kickoff and graded HIT / MISS / PUSH / VOID afterwards.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from config import CURRENT_SEASON, MEMORY, OUTPUT, PRIZEPICKS_BREAKEVEN, PROCESSED, STAT_COLUMNS

PICKS_FILE = MEMORY / "suggested_picks.csv.gz"
MAX_PICKS = 20
# Yes/no TD markets and interceptions (books use 0.5) would fill the list with near-certain unders.
EXCLUDED_STATS = {"Rush+Rec TDs", "Interceptions"}
# Against a reference line, a lean above this almost always means the line is stale (role change,
# injury, backup who started earlier), not that a sportsbook would offer it. Those are skipped.
MAX_LEAN_VS_REFERENCE = 0.75
MIN_FANTASY_FOR_PICKS = 8.0  # only players who realistically get prop lines
OU_TYPES = {"passing_yards": "Pass Yards", "passing_touchdowns": "Pass TDs", "passing_attempts": "Pass Attempts",
            "passing_completions": "Pass Completions", "rushing_yards": "Rush Yards", "receptions": "Receptions",
            "receiving_yards": "Receiving Yards"}
COLS = ["season", "week", "game_id", "kickoff", "player_id", "player", "team", "opp", "stat", "line", "line_source",
        "pick", "lean_pct", "projection", "market_over_pct", "note", "first_suggested", "last_updated", "actual", "result"]


def load() -> pd.DataFrame:
    return pd.read_csv(PICKS_FILE, low_memory=False) if PICKS_FILE.exists() else pd.DataFrame(columns=COLS)


def save(df: pd.DataFrame):
    df.to_csv(PICKS_FILE, index=False, compression="gzip")


# ----------------------------------------------------------------- lines
def market_lines() -> dict:
    """{(normalized player name, stat label): (line, market P(over))} from Polymarket prop ladders."""
    from markets import load_events, norm_name
    _, events = load_events()  # empty if missing or stale
    ladders = {}
    for ev in events:
        if not ev.get("slug", "").endswith("player-props"):
            continue
        for m in ev.get("markets", []):
            stat = OU_TYPES.get(m.get("sportsMarketType"))
            if not stat or m.get("line") is None:
                continue
            bid, ask, last = m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice")
            if bid is not None and ask is not None:
                price = (float(bid) + float(ask)) / 2
            elif last and (m.get("volumeNum") or 0) > 0:
                price = float(last)
            else:
                continue
            key = (norm_name(m["question"].split(":")[0]), stat)
            ladders.setdefault(key, []).append((float(m["line"]), price))
    out = {}
    for key, pts in ladders.items():
        if len(pts) < 2:
            continue
        pts.sort()
        lines = np.array([p[0] for p in pts])
        fitted = IsotonicRegression(increasing=False).fit_transform(lines, [p[1] for p in pts])
        i = int(np.argmin(np.abs(fitted - 0.5)))
        if 0.35 <= fitted[i] <= 0.65:
            out[key] = (float(lines[i]), float(fitted[i]))
    return out


def reference_lines() -> dict:
    """{(player_id, stat label): line} from each player's median over his last 6 games."""
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["player_id", "kickoff", "played"] + list(STAT_COLUMNS.values()))
    pg = pg[pg.played == True].sort_values("kickoff")  # noqa: E712
    recent = pg.groupby("player_id").tail(6)
    counts = recent.groupby("player_id").size()
    med = recent.groupby("player_id")[list(STAT_COLUMNS.values())].median()
    med = med[counts.reindex(med.index) >= 3]
    out = {}
    for label, col in STAT_COLUMNS.items():
        for pid, v in med[col].dropna().items():
            out[(pid, label)] = float(np.floor(v)) + 0.5
    return out


# ------------------------------------------------------------- suggestions
def relevant_players(proj_path=None) -> set:
    """Each team's main passer, plus skill players averaging MIN_FANTASY_FOR_PICKS+ fantasy points."""
    proj = pd.read_csv(proj_path or OUTPUT / "player_projections.csv", low_memory=False,
                       usecols=["player_id", "team", "position", "form_attempts", "form_fantasy_pp"])
    qbs = proj[proj.position == "QB"].sort_values("form_attempts").groupby("team").tail(1)
    others = proj[(proj.position != "QB") & (proj.form_fantasy_pp >= MIN_FANTASY_FOR_PICKS)]
    return set(qbs.player_id) | set(others.player_id)


def suggest(dists: pd.DataFrame, pp_margin: float, max_edge: float, stamp: str, proj_path=None) -> pd.DataFrame:
    from bot_predictor import over_prob
    from markets import norm_name
    if dists.empty:
        return pd.DataFrame(columns=COLS)
    required = PRIZEPICKS_BREAKEVEN["2-pick Power (3x)"] + pp_margin
    mlines, rlines = market_lines(), reference_lines()
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    inj = pd.read_csv(PROCESSED / "injuries.csv")
    inj = inj[inj.season == CURRENT_SEASON]
    status = (inj.sort_values("week").drop_duplicates("gsis_id", keep="last").set_index("gsis_id").report_status
              if len(inj) else pd.Series(dtype=str))
    rows = []
    relevant = relevant_players(proj_path)
    for r in dists[~dists.stat.isin(EXCLUDED_STATS) & dists.player_id.isin(relevant)].itertuples():
        if status.get(r.player_id) in ("Out", "Doubtful", "IR"):
            continue
        m = mlines.get((norm_name(r.player), r.stat))
        if m:
            line, mkt, source = m[0], m[1], "Polymarket line"
        elif (r.player_id, r.stat) in rlines:
            line, mkt, source = rlines[(r.player_id, r.stat)], np.nan, "recent median"
        else:
            continue
        p_over = float(over_prob(r.dist, r.center, r.scale, line))
        lean = max(p_over, 1 - p_over)
        if lean < required:
            continue
        if source == "recent median" and lean > MAX_LEAN_VS_REFERENCE:
            continue
        if not np.isnan(mkt) and abs(p_over - mkt) > max_edge:
            continue  # disagrees with a real market too much to trust
        rows.append({"season": r.season, "week": r.week, "game_id": r.game_id,
                     "kickoff": games.kickoff.get(r.game_id, ""), "player_id": r.player_id, "player": r.player,
                     "team": r.team, "opp": r.opp, "stat": r.stat, "line": line, "line_source": source,
                     "pick": "OVER" if p_over >= 0.5 else "UNDER", "lean_pct": round(100 * lean, 1),
                     "projection": round(float(r.projection), 1),
                     "market_over_pct": round(100 * mkt, 1) if not np.isnan(mkt) else np.nan,
                     "note": "Questionable" if status.get(r.player_id) == "Questionable" else "",
                     "first_suggested": stamp, "last_updated": stamp, "actual": np.nan, "result": "pending"})
    s = pd.DataFrame(rows)
    if s.empty:
        return pd.DataFrame(columns=COLS)
    s = s.sort_values("lean_pct", ascending=False).drop_duplicates("player_id").head(MAX_PICKS)
    return s


def store(new: pd.DataFrame, kickoff_passed) -> pd.DataFrame:
    """Add this run's picks to memory.

    Picks for games that have kicked off are locked. Before kickoff, a pick follows the latest
    run (keeping the time it was first suggested); a pick that stops qualifying is marked
    "withdrawn" and is not graded, so the record only counts picks that were live at kickoff."""
    key = ["game_id", "player_id", "stat"]
    old = load()
    new = new[~kickoff_passed(new.kickoff)][COLS] if len(new) else pd.DataFrame(columns=COLS)
    if len(old):
        locked_mask = kickoff_passed(old.kickoff) | old.result.isin(["HIT", "MISS", "PUSH", "VOID"])
        locked, open_ = old[locked_mask], old[~locked_mask]
        first = open_.set_index(key).first_suggested
        if len(new):
            prev = first.reindex(pd.MultiIndex.from_frame(new[key])).values
            new = new.assign(first_suggested=np.where(pd.notna(prev), prev, new.first_suggested))
        new_keys = set(map(tuple, new[key].values))
        withdrawn = open_[~open_[key].apply(tuple, axis=1).isin(new_keys)].assign(result="withdrawn")
        out = pd.concat([withdrawn, locked, new], ignore_index=True)
    else:
        out = new
    # One row per pick. A game whose kickoff moved later (a flexed or rescheduled game) used to leave the pick locked under the
    # old time and add it again under the new one, so it counted twice in the record (Dec 4, 2026 audit). The newest row wins:
    # this run's pick, then a locked one, then a withdrawn one.
    out = out.drop_duplicates(key, keep="last").reset_index(drop=True)
    save(out)
    return out


def grade() -> pd.DataFrame:
    picks = load()
    if picks.empty:
        return picks
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["game_id", "player_id", "played"] + list(STAT_COLUMNS.values()))
    pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712
    actual, result = [], []
    for r in picks.itertuples():
        # Wait for the player stats, not just the final score (they land hours later).
        final = games.stats_final if "stats_final" in games else games.played
        if r.result in ("HIT", "MISS", "PUSH", "VOID") or not bool(final.get(r.game_id, False)):
            actual.append(r.actual)
            result.append(r.result)
            continue
        k = (r.game_id, r.player_id)
        if k not in pg.index:
            actual.append(np.nan)
            result.append("VOID")  # did not play
            continue
        a = float(np.nan_to_num(pg.loc[k, STAT_COLUMNS[r.stat]]))
        actual.append(a)
        result.append("PUSH" if a == r.line else ("HIT" if (a > r.line) == (r.pick == "OVER") else "MISS"))
    picks["actual"], picks["result"] = actual, result
    save(picks)
    return picks


# ------------------------------------------------------------------ outputs
def record_summary(picks: pd.DataFrame) -> list:
    """[(item, n, hit rate, predicted lean)] for the Learning tab and the Overview."""
    g = picks[picks.result.isin(["HIT", "MISS"])] if len(picks) else picks
    if g.empty:
        return []
    out = [("All picks", len(g), (g.result == "HIT").mean(), g.lean_pct.mean() / 100)]
    for col in ("line_source", "stat"):
        for k, d in g.groupby(col):
            out.append((f"{col.replace('_', ' ').title()}: {k}", len(d), (d.result == "HIT").mean(), d.lean_pct.mean() / 100))
    for wk, d in g.groupby(["season", "week"]):
        out.append((f"Week {wk[1]}", len(d), (d.result == "HIT").mean(), d.lean_pct.mean() / 100))
    return out


def write_outputs(picks: pd.DataFrame, week):
    cur = picks[(picks.season == CURRENT_SEASON) & (picks.week == week)] if len(picks) else picks
    cur.to_csv(OUTPUT / "suggested_picks.csv", index=False)
    picks.to_csv(OUTPUT / "picks_record.csv", index=False)
