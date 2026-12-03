"""Soccer Upset Watch: an upset is the underdog winning outright (a draw is not an upset). The pre-game number is the bot's own goals
model, refitted weekly on results before each match (kept in memory, so each run only adds the new weeks); the factors are core.upset's
(rest, fixture congestion, form, clutch, grit, head-to-head). The factors are learned on decisive results (who wins when somebody
does), and the shown chances multiply that by the model's chance of a decisive result."""
import numpy as np
import pandas as pd

import model
from config import LEAGUES, MEMORY
from core import upset

BASE_FILE = MEMORY / "upset_base.csv.gz"  # pre-match win/draw/loss chances of every finished match, computed before it was played
WATCH_MIN = 0.30   # an underdog this likely to win outright or more, and pushed up by the factors, makes the watch list
WATCH_GAIN = 0.03


def season(ts):
    return np.where(ts.dt.month >= 7, ts.dt.year + 1, ts.dt.year)


def base_chances(res):
    """Pre-match chances for every finished match: refit each league weekly, predict that week (cached by match id)."""
    have = pd.read_csv(BASE_FILE, dtype={"id": str}) if BASE_FILE.exists() else pd.DataFrame(columns=["id", "home_win", "draw", "away_win"])
    todo = res[~res.id.isin(have.id)]
    rows = []
    for lg in LEAGUES:
        t = todo[todo.league == lg]
        if t.empty:
            continue
        for wk, grp in t.groupby(t.date.dt.tz_localize(None).dt.to_period("W-SUN")):
            lam = model.fit(res, lg, wk.start_time.tz_localize("UTC"))
            if lam is None:
                continue
            for r in grp.itertuples():
                p = model.probs(*lam(r.home, r.away))
                rows.append({"id": r.id, "home_win": p["home_win"], "draw": p["draw"], "away_win": p["away_win"]})
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_csv(BASE_FILE, index=False)
    return have


def games(m, preds):
    res = model.finished(m)
    base = base_chances(res)
    g = m.copy()
    g["date_ts"] = pd.to_datetime(g.date, utc=True)
    g = g.merge(base, on="id", how="left")
    for p in preds:  # upcoming: the live prediction's own expected goals (fitted on every result so far)
        q = model.probs(p["xg_home"], p["xg_away"])
        g.loc[g.id == p["id"], ["home_win", "draw", "away_win"]] = [q["home_win"], q["draw"], q["away_win"]]
    g["played"] = (g.completed.astype(str) == "True") & g.hs.notna() & g.as_.notna()
    g = g[g.played | g.home_win.notna()].copy()
    g["hs"], g["as_"] = pd.to_numeric(g.hs, errors="coerce"), pd.to_numeric(g.as_, errors="coerce")
    g[["home_win", "draw", "away_win"]] = g[["home_win", "draw", "away_win"]].astype(float)
    g["p_home"] = g.home_win / (g.home_win + g.away_win)  # two-way: who wins when somebody does
    g["season"] = season(g.date_ts)
    g["tip"] = g.date
    g["date"] = g.date_ts.dt.strftime("%Y-%m-%d")
    return g.rename(columns={"id": "game_id"}).drop(columns=["date_ts"])


def build(m, preds, stamp, kickoff):
    g = games(m, preds)
    f = upset.frame(g, [], close=1.0, rest_cap=10)
    mdl, sc, X, check = upset.fit(f, [], watch_min=0.4)
    upset.save_check(MEMORY / "upset_model.json", check)
    up = upset.watch(f, mdl, sc, X)
    if len(up):
        decisive = 1 - up.draw
        up["p_dog_base"], up["p_dog_bot"] = up.p_dog_base * decisive, up.p_dog_bot * decisive
        p_fav_win = up.p_fav_bot * decisive
        gain = up.p_dog_bot - up.p_dog_base
        up["call"] = np.where(up.p_dog_bot > p_fav_win, "Upset pick",
                              np.where((up.p_dog_bot >= WATCH_MIN) & (gain >= WATCH_GAIN), "Upset watch", ""))
        up["tip"] = [kickoff(t) for t in up.tip]
        up["away"] = up.away + " (" + up.league.map(LEAGUES) + ")"
    done = {str(r.game_id): (r.home, r.hs, r.as_) for r in g[g.played].itertuples()}
    _, record = upset.log_and_grade(MEMORY / "upset_log.csv.gz", "Soccer", up, done, stamp)
    t = upset.tab(up, record + upset.check_rows(check, "Soccer"), "Soccer", base_name="the bot's goals model (refitted weekly, before each match)",
                  watch_min=WATCH_MIN)
    t.loc[t.Section == "How it learned", "Why"] = t.loc[t.Section == "How it learned", "Why"].str.replace(
        "Upset pick: the bot makes the underdog the likelier winner.",
        "Chances are to win outright (a draw is no upset). Upset pick: the bot makes the underdog likelier to win than the favourite.",
        regex=False).str.replace(f"{100 * upset.WATCH_GAIN:.0f}+ points", f"{100 * WATCH_GAIN:.0f}+ points", regex=False)
    return t
