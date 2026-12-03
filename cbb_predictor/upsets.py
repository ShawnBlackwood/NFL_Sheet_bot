"""College Upset Watch (men's and women's): the pre-game number is the bot's own full-game model, fitted only on seasons before each
game's season (no market history is kept); the factors are core.upset's plus college's own: the poll ranking gap (a ranked favourite
draws everyone's best game) and conference games (familiar opponents keep it close)."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import model as md
from config import LEAGUES, MEMORY, PROCESSED
from core import upset
from core.tz import tip_label

WATCH_MIN = 0.38
EXTRAS = ["rank", "conf_game"]


def games(league):
    d = md.load(league)
    d["played"] = d.played.astype(str).str.lower().eq("true")
    sd = json.loads((PROCESSED / f"params_{league}.json").read_text())["Full Game"]["sd_margin"]
    done = d[d.played].dropna(subset=["hf", "af"])
    d["p_home"] = np.nan
    for s in sorted(d.season.unique()):
        tr, te = done[done.season < s], d[(d.season == s) & d.played]
        if len(tr) < 2000 or te.empty:
            continue
        mh, ma = md.fit_predict(tr, te, ("hf", "af"))
        d.loc[te.index, "p_home"] = norm.cdf((mh - ma) / sd)
    up = d[~d.played]
    if len(up):  # upcoming games: trained on every finished game, as the live model is
        mh, ma = md.fit_predict(done, up, ("hf", "af"))
        d.loc[up.index, "p_home"] = norm.cdf((mh - ma) / sd)
    d["h_rank"], d["a_rank"] = d.rank_h.clip(upper=30), d.rank_a.clip(upper=30)  # unranked (99) counts as 30
    d["conf_game"] = d.conf.astype(float)
    return d.rename(columns={"hf": "hs", "af": "as_"})


def _f(r, c):
    return r[("h_" if r.fav == r.home else "a_") + c]


def _d(r, c):
    return r[("a_" if r.fav == r.home else "h_") + c]


TEXT = {
    "rank": lambda r: (f"Ranking: {r.dog} ranked #{int(_d(r, 'rank'))}, {r.fav} " + (f"#{int(_f(r, 'rank'))}" if _f(r, "rank") <= 25 else "unranked")
                       if _d(r, "rank") <= 25 and _d(r, "rank") < _f(r, "rank") else ""),
    "conf_game": lambda r: "Conference game: familiar opponents keep it close" if r.conf_game == 1 else "",
}


def build_league(league, stamp):
    label = LEAGUES[league]["label"]
    g = games(league)
    f = upset.frame(g, EXTRAS, close=6.0, rest_cap=7)
    model, sc, X, check = upset.fit(f, EXTRAS, watch_min=WATCH_MIN, expect_extra={"rank": -1, "conf_game": -1})
    upset.save_check(MEMORY / f"upset_model_{league}.json", check)
    up = upset.watch(f, model, sc, X, TEXT, watch_min=WATCH_MIN)
    if len(up):
        up["tip"] = [tip_label(s) if isinstance(s, str) and s else d for s, d in zip(up.start_utc, up.date)]
    done = {str(r.game_id): (r.home, r.hs, r.as_) for r in g[g.played & g.hs.notna()].itertuples()}
    _, record = upset.log_and_grade(MEMORY / f"upset_log_{league}.csv.gz", label, up, done, stamp)
    return upset.tab(up, record + upset.check_rows(check, label), label, base_name="the bot's game model (trained only on earlier seasons)",
                     watch_min=WATCH_MIN, prefix=label)


def build(stamp):
    return pd.concat([build_league(lg, stamp) for lg in ("cbb", "wcbb")], ignore_index=True)
