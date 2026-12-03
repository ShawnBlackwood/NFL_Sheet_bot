"""NBA Upset Watch: the pre-game number is DraftKings' spread (from ESPN), turned into a win chance; the factors are core.upset's
plus the NBA's own: a star missing (the best scorer the team is without), the hot hand of its top scorer, and how much it leans on
threes (a three-point team swings more)."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import MEMORY, PROCESSED, RAW
from core import upset
from core.tz import tip_label

SD_MARGIN = 12.0  # NBA margins around the spread have a standard deviation of about 12 points
WATCH_MIN = 0.38  # an underdog this likely or more, and pushed up by the factors, makes the watch list
EXTRAS = ["star_out", "missing_pts", "star_heat", "threes"]


def games():
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["game_id", "team", "player", "played", "form_pts", "last5_pts", "form_tpm", "abs_pts", "abs_top_pts"])
    # per team and game: the star missing, the production missing, the top available scorer's recent heat, and three-point reliance
    pg["game_id"] = pg.game_id.astype(str)
    top = (pg.dropna(subset=["form_pts"]).sort_values("form_pts").groupby(["game_id", "team"]).tail(1)
           .assign(star_heat=lambda d: (d.last5_pts - d.form_pts).fillna(0))[["game_id", "team", "player", "star_heat"]])
    team = pg.groupby(["game_id", "team"]).agg(star_out=("abs_top_pts", "max"), missing_pts=("abs_pts", "max"),
                                                tpm=("form_tpm", "sum"), pts=("form_pts", "sum")).reset_index()
    team["threes"] = 3 * team.tpm / team.pts.replace(0, np.nan)
    team = team.merge(top, on=["game_id", "team"], how="left")
    tg["game_id"] = tg.game_id.astype(str)
    tg = tg.merge(team, on=["game_id", "team"], how="left")
    h, a = tg[tg.home == 1], tg[tg.home == 0]
    keep = ["team", "pts_for", "star_out", "missing_pts", "star_heat", "threes", "player"]
    g = h[["game_id", "date", "season", "played", "exp_margin"] + keep].merge(a[["game_id"] + keep], on="game_id", suffixes=("_h", "_a"))
    g = g.rename(columns={"team_h": "home", "team_a": "away", "pts_for_h": "hs", "pts_for_a": "as_"})
    for c in EXTRAS + ["player"]:
        g[f"h_{c}"], g[f"a_{c}"] = g.pop(f"{c}_h"), g.pop(f"{c}_a")
    g["p_home"] = norm.cdf(g.exp_margin / SD_MARGIN)  # DraftKings' spread as a win chance; no line, no pre-game number
    g["played"] = g.played.astype(bool)
    return g


def _f(r, c):
    return r[("h_" if r.fav == r.home else "a_") + c]


def _d(r, c):
    return r[("a_" if r.fav == r.home else "h_") + c]


TEXT = {
    "star_out": lambda r: f"Star out: {r.fav} without a {_f(r, 'star_out'):.0f} pts/game scorer" if _f(r, "star_out") >= 10 else "",
    "missing_pts": lambda r: f"Missing production: {r.fav} without {_f(r, 'missing_pts'):.0f} pts/game of regulars" if _f(r, "missing_pts") >= 8 else "",
    "star_heat": lambda r: (f"It factor: {_d(r, 'player')} ({r.dog}) {_d(r, 'star_heat'):+.1f} pts vs his average lately"
                            if _d(r, "star_heat") >= 2 else f"It factor: {_f(r, 'player')} ({r.fav}) cold, {_f(r, 'star_heat'):+.1f} pts vs his average"
                            if _f(r, "star_heat") <= -2 else ""),
    "threes": lambda r: f"Style: {r.dog} leans on threes ({100 * _d(r, 'threes'):.0f}% of its points), a high-variance game" if _d(r, "threes") >= 0.36 else "",
}


def build(stamp):
    g = games()
    f = upset.frame(g, EXTRAS, close=5.0, rest_cap=7)
    model, sc, X, check = upset.fit(f, EXTRAS, watch_min=WATCH_MIN, expect_extra={"star_out": -1, "missing_pts": -1, "star_heat": 1})
    upset.save_check(MEMORY / "upset_model.json", check)
    up = upset.watch(f, model, sc, X, TEXT, watch_min=WATCH_MIN)
    sched = {str(x["game_id"]): x.get("start_utc") for x in json.loads((RAW / "upcoming.json").read_text())} if (RAW / "upcoming.json").exists() else {}
    if len(up):
        up["tip"] = [tip_label(sched[str(i)]) if sched.get(str(i)) else d for i, d in zip(up.game_id, up.date)]
    done = {str(r.game_id): (r.home, r.hs, r.as_) for r in g[g.played & g.hs.notna()].itertuples()}
    _, record = upset.log_and_grade(MEMORY / "upset_log.csv.gz", "NBA", up, done, stamp)
    return upset.tab(up, record + upset.check_rows(check, "NBA"), "NBA", base_name="DraftKings spread (via ESPN)", watch_min=WATCH_MIN)
