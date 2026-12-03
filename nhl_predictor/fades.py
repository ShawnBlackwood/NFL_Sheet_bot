"""NHL Player Under Watch: which skaters are likely to finish below their last-10-game average tonight (shots on goal, points),
judged on the matchup and the game around them. See core/fade.py for the method."""
import json

import numpy as np
import pandas as pd

from config import MEMORY, PROCESSED, RAW
from core import fade
from core.tz import tip_label

WINDOW = 10
STATS = {"sog": "Shots on Goal", "pts": "Points"}
MIN_TOI = 14          # regular skaters only
MIN_LEVEL = {"sog": 1.8, "pts": 0.5}  # where books post props
FEATS = ["hot", "opp_d", "opp_ga", "b2b", "road", "toi_trend", "returning", "rest_edge"]
EXPECT = {"hot": 1, "opp_d": 1, "opp_ga": 1, "b2b": 1, "road": 1, "toi_trend": -1, "returning": 1, "rest_edge": 1}


def frame(stat):
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    pg = pg[pg.pos != "G"].copy()
    pg["played"] = pg.played.astype(str).eq("True")
    pg = pg.sort_values(["player_id", "date", "game_id"])
    on = pg.played & (pg.toi.fillna(0) > 0)
    v = pg[stat].where(on)
    played_only = pg.assign(v=v)[on]
    pg["recent_after"] = played_only.groupby(["player_id", "season"]).v.transform(lambda s: s.rolling(WINDOW, min_periods=WINDOW).mean())
    pg["recent"] = pg.groupby(["player_id", "season"]).recent_after.transform(lambda s: s.ffill().shift(1))
    pg["last5"] = pg[f"last5_{stat}"]
    form = pg[f"form_{stat}"]
    pg["form"] = form
    pg["hot"] = (pg.recent - form) / form.abs().clip(lower=0.3)                   # recent stretch above his usual level
    lg_sa = pg.groupby("season").opp_form_sa.transform("mean")  # league level this season (not just the teams playing that day)
    lg_ga = pg.groupby("season").opp_form_ga.transform("mean")
    pg["opp_d"] = -(pg.opp_form_sa - lg_sa)                                       # opponent allows fewer shots than the league
    pg["opp_ga"] = -(pg.opp_form_ga - lg_ga)                                      # ...and fewer goals
    pg["b2b"] = pg.b2b.fillna(0).astype(float)
    pg["road"] = 1 - pg.home.astype(float)
    pg["toi_trend"] = pg.last5_toi - pg.form_toi                                  # ice time rising (+) or falling (-)
    pg["returning"] = (pg.games_missed.fillna(0) > 0).astype(float)
    pg["rest_edge"] = (pg.opp_rest_days.fillna(2) - pg.rest_days.fillna(2)).clip(-3, 3)  # opponent better rested
    pg["under"] = np.where(on & pg.recent.notna(), (v < pg.recent).astype(float), np.nan)
    pg["stat"] = stat
    keep = (pg.form_toi.fillna(0) >= MIN_TOI) & (pg.recent >= MIN_LEVEL[stat])
    return pg[keep & pg.recent.notna()].rename(columns={"name": "player"})


def _t(fmt, cond):
    return lambda r: fmt(r) if cond(r) else ""


TEXT = {
    "hot": _t(lambda r: f"Hot streak: last {WINDOW} avg {r.recent:.2f} vs usual {r.form:.2f}, due to cool", lambda r: r.recent > 1.1 * r.form),
    "opp_d": _t(lambda r: f"Defence: {r.opp} allows {r.opp_form_sa:.0f} shots/game, below the league", lambda r: r.opp_d > 1),
    "opp_ga": _t(lambda r: f"{r.opp} allows {r.opp_form_ga:.1f} goals/game, below the league", lambda r: r.opp_ga > 0.2),
    "b2b": _t(lambda r: "Second night of a back-to-back", lambda r: r.b2b == 1),
    "road": _t(lambda r: "Road game", lambda r: r.road == 1),
    "toi_trend": _t(lambda r: f"Ice time falling: {r.last5_toi:.1f} min lately vs {r.form_toi:.1f}", lambda r: r.toi_trend < -1),
    "returning": _t(lambda r: "Returning from a missed stretch", lambda r: r.returning == 1),
    "rest_edge": _t(lambda r: "Opponent better rested", lambda r: r.rest_edge >= 1),
}


def build(stamp):
    sched = json.loads((RAW / "upcoming.json").read_text()) if (RAW / "upcoming.json").exists() else []
    sched = {str(x["game_id"]): x.get("start_utc") or x.get("start") for x in sched}
    checks, ups, done = {}, [], {}
    for stat in STATS:
        d = frame(stat)
        m, mu, sd, kept, check, usual = fade.fit_stat(d[d.under.notna()], FEATS, EXPECT)
        checks[stat] = check
        up = fade.flag(d[~d.played], m, mu, sd, kept, usual, TEXT)
        if len(up):
            up["tip"] = [tip_label(sched[str(i)]) if sched.get(str(i)) else dt for i, dt in zip(up.game_id, up.date)]
            ups.append(up)
        fin = d[d.played & d[stat].notna()]
        done.update({(str(r.game_id), r.player, stat): float(getattr(r, stat)) for r in fin.itertuples(index=False)})
    up = pd.concat(ups, ignore_index=True) if ups else pd.DataFrame()
    (MEMORY / "fade_model.json").write_text(json.dumps(checks))
    record = fade.log_and_grade(MEMORY / "fade_log.csv.gz", "NHL", up, done, stamp)
    return fade.tab_rows(up, checks, "NHL", WINDOW, STATS, record)
