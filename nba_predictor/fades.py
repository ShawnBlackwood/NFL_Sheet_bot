"""NBA Player Under Watch: who is likely to finish below his last-10-game average tonight (points, rebounds, assists), judged on the
matchup and the game around him. See core/fade.py for the method."""
import json

import numpy as np
import pandas as pd

from config import MEMORY, PROCESSED, RAW
from core import fade
from core.tz import tip_label

WINDOW = 10
STATS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists"}
MIN_FORM_MIN = 18   # rotation players only: someone playing 10 minutes swings too much to read
# "teammates back" was tried and dropped: for upcoming games the absences are only what the injury report knows (late scratches are
# missing), so the factor read differently live than in training and pushed flags toward the under.
FEATS = ["hot", "opp_d", "pace", "blowout", "b2b", "road", "min_trend", "vs_hist", "returning"]
MIN_LEVEL = {"pts": 8, "reb": 4, "ast": 3}  # flags only where books post props: a 2-assist player is not a prop
EXPECT = {"hot": 1, "opp_d": 1, "pace": 1, "blowout": 1, "b2b": 1, "road": 1, "min_trend": -1, "help_back": 1, "vs_hist": -1, "returning": 1}


def frame(stat):
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    pg["played"] = pg.played.astype(str).eq("True")
    pg = pg.sort_values(["player_id", "date"])
    on = pg.played & (pg["min"].fillna(0) > 0)
    v = pg[stat].where(on)
    g = pg.groupby("player_id")
    # his last WINDOW games THIS season (games he played); upcoming rows carry the latest value
    vv = pg[stat].where(on)
    played_only = pg.assign(v=vv)[on]
    roll = played_only.groupby(["player_id", "season"]).v.transform(lambda s: s.rolling(WINDOW, min_periods=WINDOW).mean())
    pg["recent_after"] = roll  # average including this game: becomes the next game's "recent"
    pg["recent"] = pg.groupby(["player_id", "season"]).recent_after.transform(lambda s: s.ffill().shift(1))
    pg["last5"] = pg[f"last5_{stat}"] if f"last5_{stat}" in pg else np.nan
    # factors, measured before the game
    form = pg[f"form_{stat}"]
    pg["hot"] = (pg.recent - form) / form.abs().clip(lower=1)                         # recent stretch above his season level
    lg = pg.groupby("season").opp_form_allowed.transform("mean")  # league level this season (not just the teams playing that day)
    pg["opp_d"] = -(pg.opp_form_allowed - lg)                                           # opponent allows fewer points than the league
    pg["pace"] = -(pg.total_line.fillna(pg.team_form_total) - pg.team_form_total)       # a lower-scoring game than his team's usual
    pg["blowout"] = pg.exp_margin.abs().fillna(0)                                       # a lopsided spread: starters sit late
    pg["b2b"] = pg.b2b.fillna(0).astype(float)
    pg["road"] = 1 - pg.home.astype(float)
    pg["min_trend"] = pg.last5_min - pg.form_min                                        # minutes rising (+) or falling (-)
    pg["help_back"] = (g.abs_pts.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()) - pg.abs_pts).fillna(0)  # teammates back
    pg["vs_hist"] = pg.get(f"vs_{stat}_diff", pd.Series(0, index=pg.index)).fillna(0)  # his record against this opponent
    pg["returning"] = (pg.games_missed.fillna(0) > 0).astype(float)
    pg["under"] = np.where(on & pg.recent.notna(), (v < pg.recent).astype(float), np.nan)
    pg["stat"] = stat
    keep = (pg.form_min.fillna(0) >= MIN_FORM_MIN) & (pg.last5_min.fillna(0) >= 15) & (pg.recent >= MIN_LEVEL[stat])
    return pg[keep & pg.recent.notna()]


def _t(fmt, cond):
    return lambda r: fmt(r) if cond(r) else ""


TEXT = {
    "hot": _t(lambda r: f"Hot streak: last {WINDOW} avg {r.recent:.1f} vs season {r.form:.1f}, due to cool", lambda r: r.recent > 1.08 * r.form),
    "opp_d": _t(lambda r: f"Defence: {r.opp} allows {r.opp_form_allowed:.0f} pts/game, below the league", lambda r: r.opp_d > 2),
    "pace": _t(lambda r: f"Slow game: total {r.total_line:.1f} vs his team's usual {r.team_form_total:.0f}", lambda r: r.pace > 3 and r.total_line == r.total_line),
    "blowout": _t(lambda r: f"Blowout risk: spread {abs(r.exp_margin):.1f}, starters may sit late", lambda r: r.blowout >= 9),
    "b2b": _t(lambda r: "Second night of a back-to-back", lambda r: r.b2b == 1),
    "road": _t(lambda r: "Road game", lambda r: r.road == 1),
    "min_trend": _t(lambda r: f"Minutes falling: {r.last5_min:.0f} lately vs {r.form_min:.0f}", lambda r: r.min_trend < -2),
    "vs_hist": _t(lambda r: "Has run below his average against this opponent", lambda r: r.vs_hist < 0),
    "returning": _t(lambda r: "Returning from a missed stretch", lambda r: r.returning == 1),
}


def build(stamp):
    sched = json.loads((RAW / "upcoming.json").read_text()) if (RAW / "upcoming.json").exists() else []
    sched = {str(x["game_id"]): x.get("start_utc") for x in sched}
    checks, ups, done = {}, [], {}
    for stat in STATS:
        d = frame(stat).assign(form=lambda x: x[f"form_{stat}"])
        hist = d[d.under.notna()]
        m, mu, sd, kept, check, usual = fade.fit_stat(hist, FEATS, EXPECT)
        checks[stat] = check
        up = d[~d.played]
        up = fade.flag(up, m, mu, sd, kept, usual, TEXT)
        if len(up):
            up["tip"] = [tip_label(sched[str(i)]) if sched.get(str(i)) else dt for i, dt in zip(up.game_id, up.date)]
            ups.append(up)
        fin = d[d.played & d[stat].notna()]
        done.update({(str(r.game_id), r.player, stat): float(getattr(r, stat)) for r in fin.itertuples(index=False)})
    up = pd.concat(ups, ignore_index=True) if ups else pd.DataFrame()
    (MEMORY / "fade_model.json").write_text(json.dumps(checks))
    record = fade.log_and_grade(MEMORY / "fade_log.csv.gz", "NBA", up, done, stamp)
    return fade.tab_rows(up, checks, "NBA", WINDOW, STATS, record)
