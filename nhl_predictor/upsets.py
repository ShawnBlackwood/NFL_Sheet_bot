"""NHL Upset Watch: the pre-game number is the bot's own team model (games.py), fitted only on seasons before each game's season
(no market history is kept); the factors are core.upset's plus the NHL's own: shot share (who drives play), and luck — a team whose
shooting and save percentages run hot (PDO) tends to come back to earth."""
import json

import numpy as np
import pandas as pd

import games as gm
from config import MEMORY, PROCESSED, RAW
from core import upset
from core.tz import tip_label

WATCH_MIN = 0.45  # an underdog this likely or more, and pushed up by the factors, makes the watch list
EXTRAS = ["shot_share", "luck"]


def games():
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    tg["shot_share"] = tg.form_sf / (tg.form_sf + tg.form_sa)
    tg["luck"] = tg.form_gf / tg.form_sf.replace(0, np.nan) + (1 - tg.form_ga / tg.form_sa.replace(0, np.nan))
    f = gm.frame(tg)
    for c in EXTRAS:
        side = tg[["game_id", "team", c]]
        f = f.merge(side.rename(columns={"team": "home", c: f"h_{c}"}), on=["game_id", "home"], how="left")
        f = f.merge(side.rename(columns={"team": "away", c: f"a_{c}"}), on=["game_id", "away"], how="left")
    f["p_home"] = np.nan
    done = f[f.played == True].dropna(subset=gm.cols() + ["hg", "ag"])  # noqa: E712
    for s in sorted(f.season.unique()):
        tr = done[done.season < s]
        te = f[(f.season == s)].dropna(subset=gm.cols())
        if len(tr) < 500 or te.empty:
            continue
        lh, la = gm.fit_predict(tr, te)
        f.loc[te.index, "p_home"] = gm.win_prob(lh, la)
    up = f[f.played == False].dropna(subset=gm.cols())  # noqa: E712
    if len(up):  # upcoming games: the production model, trained on every finished game
        lh, la = gm.fit_predict(done, up)
        f.loc[up.index, "p_home"] = gm.win_prob(lh, la)
    f = f.rename(columns={"hg": "hs", "ag": "as_"})
    f["played"] = f.played.astype(bool)
    return f


def _f(r, c):
    return r[("h_" if r.fav == r.home else "a_") + c]


def _d(r, c):
    return r[("a_" if r.fav == r.home else "h_") + c]


TEXT = {
    "shot_share": lambda r: (f"Style: {r.dog} drives play better ({100 * _d(r, 'shot_share'):.0f}% of shots vs {r.fav} {100 * _f(r, 'shot_share'):.0f}%)"
                             if _d(r, "shot_share") > _f(r, "shot_share") + 0.005 else ""),
    "luck": lambda r: f"Luck: {r.fav}'s shooting and save percentages running hot (PDO {100 * _f(r, 'luck'):.1f}), due to cool off" if _f(r, "luck") > 1.0 else "",
}


def build(stamp):
    g = games()
    f = upset.frame(g, EXTRAS, close=1.0, rest_cap=7)
    model, sc, X, check = upset.fit(f, EXTRAS, watch_min=WATCH_MIN, expect_extra={"shot_share": 1, "luck": -1})
    upset.save_check(MEMORY / "upset_model.json", check)
    up = upset.watch(f, model, sc, X, TEXT, watch_min=WATCH_MIN)
    p = RAW / "upcoming.json"
    sched = {str(x["game_id"]): x.get("start_utc") for x in json.loads(p.read_text())} if p.exists() else {}
    if len(up):
        up["tip"] = [tip_label(sched[str(i)]) if sched.get(str(i)) else d for i, d in zip(up.game_id, up.date)]
    done = {str(r.game_id): (r.home, r.hs, r.as_) for r in g[g.played & g.hs.notna()].itertuples()}
    _, record = upset.log_and_grade(MEMORY / "upset_log.csv.gz", "NHL", up, done, stamp)
    return upset.tab(up, record + upset.check_rows(check, "NHL"), "NHL", base_name="the bot's team model (trained only on earlier seasons)", watch_min=WATCH_MIN)
