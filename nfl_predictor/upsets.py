"""NFL Upset Watch: the pre-game number is the Vegas moneyline (no-vig), else the spread; the factors are core.upset's plus the NFL's
own: a quarterback change (the "it" factor of the position), turnover luck (a takeaway margin that tends not to last), underlying play
(EPA per play, which scores and records can hide) and division rivalries (familiar opponents keep games close)."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from config import MEMORY, PROCESSED
from core import upset
from core.tz import et_naive_to_ct

WATCH_MIN = 0.38
EXTRAS = ["qb_change", "turnover_luck", "epa", "div_game"]


def games():
    g = pd.read_csv(PROCESSED / "games.csv")
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    tg["turnover_luck"] = tg.form_takeaways - tg.form_turnovers
    tg["epa"] = tg.form_off_epa_play - tg.form_def_epa_play
    g = g[g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])].copy()
    for side, pre in (("home", "h_"), ("away", "a_")):
        t = tg[["game_id", "team", "turnover_luck", "epa"]].rename(columns={"team": f"{side}_team", "turnover_luck": f"{pre}turnover_luck", "epa": f"{pre}epa"})
        g = g.merge(t, on=["game_id", f"{side}_team"], how="left")
        # quarterback change: tonight's listed starter is not the one who started the team's previous game
        q = pd.concat([g[["game_id", "kickoff", "home_team", "home_qb_id"]].set_axis(["game_id", "kickoff", "team", "qb"], axis=1),
                       g[["game_id", "kickoff", "away_team", "away_qb_id"]].set_axis(["game_id", "kickoff", "team", "qb"], axis=1)])
        q = q.sort_values(["team", "kickoff"])
        q["qb_change"] = ((q.qb != q.groupby("team").qb.shift(1)) & q.qb.notna() & q.groupby("team").qb.shift(1).notna()).astype(float)
        g = g.merge(q[["game_id", "team", "qb_change"]].rename(columns={"team": f"{side}_team", "qb_change": f"{pre}qb_change"}),
                    on=["game_id", f"{side}_team"], how="left")
    ml = g.home_moneyline.notna() & g.away_moneyline.notna()
    imp = lambda x: np.where(x < 0, -x / (-x + 100), 100 / (x + 100))  # noqa: E731
    ph = imp(g.home_moneyline.fillna(100)) / (imp(g.home_moneyline.fillna(100)) + imp(g.away_moneyline.fillna(100)))
    g["p_home"] = np.where(ml, ph, norm.cdf(g.spread_line / 13.5))
    g["p_home"] = g.p_home.where(ml | g.spread_line.notna())
    out = g.rename(columns={"home_team": "home", "away_team": "away", "home_score": "hs", "away_score": "as_", "gameday": "date"})
    out["played"] = out.hs.notna()
    out["h_qb"], out["a_qb"] = out.home_qb_name, out.away_qb_name
    return out


def _f(r, c):
    return r[("h_" if r.fav == r.home else "a_") + c]


def _d(r, c):
    return r[("a_" if r.fav == r.home else "h_") + c]


TEXT = {
    "qb_change": lambda r: f"QB change: {r.fav} starting {_f(r, 'qb')}, not last week's starter" if _f(r, "qb_change") == 1 else "",
    "turnover_luck": lambda r: f"Turnover luck: {r.fav} living on a {_f(r, 'turnover_luck'):+.1f} turnover margin per game" if _f(r, "turnover_luck") > 0.5 else "",
    "epa": lambda r: f"Underlying play: {r.dog} better per play (EPA {_d(r, 'epa'):+.2f} vs {_f(r, 'epa'):+.2f})" if _d(r, "epa") > _f(r, "epa") else "",
    "div_game": lambda r: "Division rivalry: familiar opponents keep it close" if r.div_game == 1 else "",
}


def build(stamp):
    g = games()
    f = upset.frame(g, EXTRAS, close=8.0, rest_cap=14)
    model, sc, X, check = upset.fit(f, EXTRAS, watch_min=WATCH_MIN,
                                    expect_extra={"qb_change": -1, "turnover_luck": -1, "epa": 1, "div_game": -1})
    upset.save_check(MEMORY / "upset_model.json", check)
    up = upset.watch(f, model, sc, X, TEXT, watch_min=WATCH_MIN)
    if len(up):
        up["tip"] = [et_naive_to_ct(pd.Series([k])).iloc[0] if isinstance(k, str) else d for k, d in zip(up.kickoff, up.date)]
    done = {str(r.game_id): (r.home, r.hs, r.as_) for r in g[g.played].itertuples()}
    _, record = upset.log_and_grade(MEMORY / "upset_log.csv.gz", "NFL", up, done, stamp)
    return upset.tab(up, record + upset.check_rows(check, "NFL"), "NFL", base_name="Vegas moneyline (no-vig)", watch_min=WATCH_MIN)
