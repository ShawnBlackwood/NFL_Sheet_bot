"""Upset Watch: which favourites the bot thinks are in danger, and why.

Every sheet hands in its games (finished and upcoming) with a pre-game chance that the home side wins (the market's where the sheet
has one, else the bot's own) and any sport-specific factors. From the finished games before each game, every team gets:

  rest        days since its last game, and how many games it has played in the last 4 days (fatigue)
  momentum    its recent margin (last few games, weighted) against its season-long margin
  clutch      its record in close games (shrunk toward .500 until it has played a few)
  grit        how it plays in the game after a loss, against its own average (the "will" to bounce back)
  volatility  how widely its margins swing: an underdog that swings widely springs more upsets
  head2head   the home side's record in the last meetings of the two teams
  schedule    a running team rating that accounts for who each team played (an Elo on scoring margins), giving three factors:
              - form vs schedule: recent margins against what the opponents' strength said they should be (beating three bad teams
                by 15 counts for less than raw momentum suggests)
              - steps up: how the underdog does against stronger opponents than itself, against expectation
              - plays down: how the favourite does against weaker opponents than itself, against expectation
  + extras    sport factors the sheet adds, e.g. a star missing, the favourite's shooting luck, a division rivalry

A logistic regression learns, from the sheet's own finished games, how far each factor moves the favourite's chance beyond the
pre-game number (so it only counts what the market or model did not already price in). It is checked on the latest season it did
not train on. For each upcoming game it gives the bot's upset chance and the factors that pushed it, and calls:

  Upset pick   the bot makes the underdog the more likely winner (its upset chance is 50% or more)
  Upset watch  the bot's upset chance is at least WATCH_MIN and at least WATCH_GAIN above the pre-game number

The calls are logged and graded (core.upset.log_and_grade), so the tab shows how the Upset Watch has really done."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

WATCH_MIN, WATCH_GAIN = 0.38, 0.04
SCHEDULE = ["sos_form", "steps_up", "plays_down"]  # tried on the check season; kept for a sport only if they lower its log loss
BASE = ["rest", "fatigue", "momentum", "clutch", "grit", "volatility"] + SCHEDULE
RATING_K, RATING_CARRY = 0.08, 0.6   # rating update per game (share of the surprise) and how much carries into a new season
LABEL = {"rest": "Rest", "fatigue": "Fatigue", "momentum": "Momentum", "clutch": "Clutch", "grit": "Grit / bounce-back",
         "volatility": "Volatility", "h2h": "Head-to-head",
         "sos_form": "Form vs schedule", "steps_up": "Steps up vs stronger teams", "plays_down": "Plays down to weaker teams",
         # sport-specific factors
         "star_out": "Star out", "missing_pts": "Missing production", "star_heat": "Star heat (it factor)", "threes": "Three-point reliance",
         "shot_share": "Shot share", "luck": "Luck (PDO)", "qb_change": "QB change", "turnover_luck": "Turnover luck",
         "epa": "Play quality (EPA)", "div_game": "Division game", "rank": "Ranking", "conf_game": "Conference game", "xg": "Expected goals"}
LOG_COLS = ["sport", "game_id", "date", "favourite", "underdog", "p_dog_base", "p_dog_bot", "call", "why", "first_logged", "dog_won"]


def _prior_ewm(s, hl):
    return s.shift(1).ewm(halflife=hl, ignore_na=True).mean()


def ratings(games):
    """Point-in-time team ratings (expected margin vs an average team) before every game: an Elo on scoring margins, so a team's
    rating rises only when it beats what its opponents' ratings said. Returns game_id -> (home rating, away rating) before the game."""
    g = games.sort_values(["date", "game_id"])
    R, season, out = {}, {}, {}
    for r in g.itertuples(index=False):
        for tm in (r.home, r.away):
            if season.get(tm, r.season) != r.season:  # new season: keep part of last season's level
                R[tm] = RATING_CARRY * R.get(tm, 0.0)
            season[tm] = r.season
        rh, ra = R.get(r.home, 0.0), R.get(r.away, 0.0)
        out[r.game_id] = (rh, ra)
        if r.played and r.hs == r.hs and r.as_ == r.as_:
            surprise = (r.hs - r.as_) - (rh - ra)
            R[r.home], R[r.away] = rh + RATING_K * surprise, ra - RATING_K * surprise
    return pd.DataFrame([(k, a, b) for k, (a, b) in out.items()], columns=["game_id", "r_home", "r_away"])


def team_form(games, close=5.0, rest_cap=10, hl=4):
    """One row per team per game with point-in-time factors (only games before it count)."""
    g = games.copy()
    g["date_dt"] = pd.to_datetime(g.date)
    g = g.merge(ratings(g), on="game_id", how="left")
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        m = (g.hs - g.as_) if side == "home" else (g.as_ - g.hs)
        rows.append(pd.DataFrame({"game_id": g.game_id, "date_dt": g.date_dt, "season": g.season, "team": g[side],
                                  "opp": g[opp], "margin": m, "played": g.played,
                                  "rating": g[f"r_{side}"], "opp_rating": g[f"r_{opp}"]}))
    t = pd.concat(rows, ignore_index=True).sort_values(["team", "date_dt", "game_id"]).reset_index(drop=True)
    by = t.groupby("team", sort=False)
    t["rest"] = by.date_dt.diff().dt.days.clip(upper=rest_cap).fillna(rest_cap)
    # games in the 4 days before (fatigue): count of the team's previous games with date within 4 days
    t["fatigue"] = 0.0
    for k in (1, 2, 3):
        prev = by.date_dt.shift(k)
        t["fatigue"] += ((t.date_dt - prev).dt.days <= 4).astype(float)
    pm = t.margin.where(t.played)
    t["form"] = pm.groupby(t.team).transform(lambda s: _prior_ewm(s, hl))
    t["season_m"] = pm.groupby([t.team, t.season]).transform(lambda s: s.shift(1).expanding().mean())
    t["momentum"] = (t.form - t.season_m).fillna(0)
    t["volatility"] = pm.groupby(t.team).transform(lambda s: s.shift(1).rolling(15, min_periods=4).std())
    close_g = (pm.abs() <= close) & pm.notna()
    cw = (close_g & (pm > 0)).astype(float).groupby(t.team).transform(lambda s: s.shift(1).rolling(40, min_periods=1).sum()).fillna(0)
    cn = close_g.astype(float).groupby(t.team).transform(lambda s: s.shift(1).rolling(40, min_periods=1).sum()).fillna(0)
    t["clutch"] = (cw + 3) / (cn + 6) - 0.5
    t["clutch_w"], t["clutch_n"] = cw, cn
    # grit: margin in games right after a loss, against the team's own season average, shrunk toward 0
    after_loss = pm.groupby(t.team).shift(1) < 0
    rel = (pm - t.season_m).where(after_loss)
    gs = rel.groupby(t.team).transform(lambda s: s.shift(1).rolling(20, min_periods=1).sum()).fillna(0)
    gn = rel.notna().astype(float).groupby(t.team).transform(lambda s: s.shift(1).rolling(20, min_periods=1).sum()).fillna(0)
    t["grit"] = gs / (gn + 5)
    # schedule-aware form: margin against what the two ratings said, before the game (positive = beat expectations)
    resid = (pm - (t.rating - t.opp_rating)).where(t.played)
    t["sos_form"] = resid.groupby(t.team).transform(lambda s: _prior_ewm(s, hl)).fillna(0)
    t["sos"] = t.opp_rating.where(t.played).groupby(t.team).transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())

    def split(mask, prior=4):  # shrunk average surprise in the team's last 30 games of one kind (stronger / weaker opponents)
        x = resid.where(mask)
        s_ = x.groupby(t.team).transform(lambda s: s.shift(1).rolling(30, min_periods=1).sum()).fillna(0)
        n_ = x.notna().astype(float).groupby(t.team).transform(lambda s: s.shift(1).rolling(30, min_periods=1).sum()).fillna(0)
        return s_ / (n_ + prior), n_
    t["vs_stronger"], t["n_stronger"] = split(t.opp_rating > t.rating)
    t["vs_weaker"], t["n_weaker"] = split(t.opp_rating <= t.rating)
    t["n_prior"] = by.cumcount()
    return t


def head2head(games, years=3, last=5):
    """The home side's shrunk share of wins in the last meetings of the two teams (0 = even), per game."""
    g = games.sort_values("date").reset_index(drop=True)
    g["date_dt"] = pd.to_datetime(g.date)
    hist = {}
    out = np.zeros(len(g))
    wins_out = [""] * len(g)
    for i, r in enumerate(g.itertuples()):
        key = frozenset((r.home, r.away))
        past = [x for x in hist.get(key, []) if (r.date_dt - x[0]).days <= 365 * years][-last:]
        w = sum(1 for x in past if x[1] == r.home)
        out[i] = (w + 1) / (len(past) + 2) - 0.5
        wins_out[i] = f"{w}-{len(past) - w}" if past else ""
        if r.played and pd.notna(r.hs) and r.hs != r.as_:
            hist.setdefault(key, []).append((r.date_dt, r.home if r.hs > r.as_ else r.away))
    return pd.DataFrame({"game_id": g.game_id.values, "h2h": out, "h2h_rec": wins_out})


def frame(games, extras=(), close=5.0, rest_cap=10):
    """Favourite-perspective table: one row per game, factors as favourite minus underdog."""
    t = team_form(games, close, rest_cap)
    cols = ["game_id", "team"] + [c for c in BASE if c not in ("steps_up", "plays_down")] + \
        ["clutch_w", "clutch_n", "n_prior", "form", "season_m", "vs_stronger", "n_stronger", "vs_weaker", "n_weaker", "sos", "rating"]
    g = games.merge(t[cols].rename(columns={"team": "home", **{c: f"h_{c}" for c in cols[2:]}}), on=["game_id", "home"], how="left")
    g = g.merge(t[cols].rename(columns={"team": "away", **{c: f"a_{c}" for c in cols[2:]}}), on=["game_id", "away"], how="left")
    g = g.merge(head2head(games), on="game_id", how="left")
    fav_home = g.p_home >= 0.5
    sgn = np.where(fav_home, 1.0, -1.0)
    g["fav"], g["dog"] = np.where(fav_home, g.home, g.away), np.where(fav_home, g.away, g.home)
    g["p_fav"] = np.where(fav_home, g.p_home, 1 - g.p_home)
    for c in ("rest", "fatigue", "momentum", "clutch", "grit", "sos_form"):
        g[c] = sgn * (g[f"h_{c}"] - g[f"a_{c}"])
    g["volatility"] = np.where(fav_home, g.a_volatility, g.h_volatility)  # the underdog's swings
    g["steps_up"] = np.where(fav_home, g.a_vs_stronger, g.h_vs_stronger)   # how the underdog does against better teams
    g["plays_down"] = np.where(fav_home, g.h_vs_weaker, g.a_vs_weaker)     # how the favourite does against weaker teams
    g["h2h"] = sgn * g.h2h
    for c in extras:  # a side factor is favourite minus underdog; a game factor (no h_/a_ columns, e.g. a rivalry) is taken as is
        g[c] = sgn * (g[f"h_{c}"] - g[f"a_{c}"]) if f"h_{c}" in g else g[c] if c in g else 0.0
    g["fav_won"] = np.where(g.played & g.hs.notna() & (g.hs != g.as_), ((g.hs > g.as_) == fav_home).astype(float), np.nan)
    g["z"] = np.log(np.clip(g.p_fav, 0.02, 0.98) / (1 - np.clip(g.p_fav, 0.02, 0.98)))
    return g


# The direction each factor should push the favourite's chance (factor = favourite minus underdog, volatility = the underdog's).
# A factor that comes out the other way is more likely noise than insight with a season or two of games: it is dropped and the
# model refitted, so every reason the tab gives points the way common sense does.
EXPECT = {"rest": 1, "fatigue": -1, "momentum": 1, "clutch": 1, "grit": 1, "volatility": -1, "h2h": 1,
          "sos_form": 1, "steps_up": -1, "plays_down": 1}


class OffsetLogit:
    """logit P(favourite wins) = a + b*z + w . x, where z is the pre-game number's log-odds: only the factors' weights w are
    penalised (L2), so the factors add to the pre-game number instead of replacing it."""

    def __init__(self, lam=4.0):
        self.lam = lam

    def fit(self, Z, X, y):
        from scipy.optimize import minimize
        k = X.shape[1]

        def loss(t):
            eta = t[0] + t[1] * Z + X @ t[2:]
            p = 1 / (1 + np.exp(-eta))
            ll = -np.sum(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))
            g = p - y
            grad = np.concatenate([[g.sum(), (g * Z).sum()], X.T @ g + 2 * self.lam * t[2:]])
            return ll + self.lam * np.sum(t[2:] ** 2), grad
        t = minimize(loss, np.r_[0.0, 1.0, np.zeros(k)], jac=True, method="L-BFGS-B").x
        self.a, self.b, self.w = t[0], t[1], t[2:]
        return self

    def proba(self, Z, X):
        return 1 / (1 + np.exp(-(self.a + self.b * Z + X @ self.w)))


def _fit_signed(tr, X, expect):
    X = [c for c in X if c != "z"]
    while True:
        sc = StandardScaler().fit(tr[X]) if X else None
        xs = sc.transform(tr[X]) if X else np.zeros((len(tr), 0))
        m = OffsetLogit().fit(tr.z.values, xs, tr.fav_won.values)
        bad = [c for c, w in zip(X, m.w) if expect.get(c) and np.sign(w) != expect[c]]
        if not bad:
            return m, sc, X
        X = [c for c in X if c not in bad]


def fit(g, extras, expect_extra=None, min_prior=5, watch_min=WATCH_MIN):
    """The factor model, trained on finished games where both teams have history. Returns (model, scaler, feats, check)."""
    expect = {**EXPECT, **(expect_extra or {})}
    tr = g[g.fav_won.notna() & g.p_home.notna() & (g.h_n_prior >= min_prior) & (g.a_n_prior >= min_prior)].copy()
    X = ["z"] + BASE + ["h2h"] + list(extras)
    tr[X] = tr[X].fillna(0)
    check = {"games": len(tr)}
    if len(tr) < 200:
        return None, None, X, {**check, "note": "too few finished games with history to learn the factors yet"}
    last = tr.season.max()
    a, b = tr[tr.season < last], tr[tr.season == last]
    if len(a) >= 200 and len(b) >= 50:
        y = b.fav_won.values
        ll = lambda q: float(-np.mean(y * np.log(np.clip(q, 1e-3, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-3, 1))))  # noqa: E731

        def held_out(feats):
            m, sc, Xa = _fit_signed(a, feats, expect)
            return m.proba(b.z.values, sc.transform(b[Xa]) if Xa else np.zeros((len(b), 0)))
        p = held_out(X)
        without = [c for c in X if c not in SCHEDULE]
        p0 = held_out(without)
        if ll(p0) <= ll(p):  # the schedule factors did not help on the check: leave them out for this sport
            X, p, check["schedule_factors"] = without, p0, f"left out (log loss {ll(p):.4f} with them vs {ll(p0):.4f} without)"
        else:
            check["schedule_factors"] = f"kept (log loss {ll(p):.4f} with them vs {ll(p0):.4f} without)"
        up_b = (1 - b.p_fav.values) >= watch_min
        flag = ((1 - p) >= 0.5) | (((1 - p) >= watch_min) & ((1 - p) - (1 - b.p_fav.values) >= WATCH_GAIN))
        check.update({"checked_on_season": int(last), "check_games": len(b), "logloss_pregame": round(ll(b.p_fav.values), 4),
                      "logloss_with_factors": round(ll(p), 4),
                      "upsets_in_check_pct": round(100 * float(1 - y.mean()), 1),
                      "watch_min": watch_min, "flagged_in_check": int(flag.sum()),
                      "flagged_upset_pct": round(100 * float(1 - y[flag].mean()), 1) if flag.any() else None,
                      "flagged_pregame_pct": round(100 * float((1 - b.p_fav.values)[flag].mean()), 1) if flag.any() else None,
                      "pregame_dog_38_upset_pct": round(100 * float(1 - y[up_b].mean()), 1) if up_b.any() else None})
    m, sc, X = _fit_signed(tr, X, expect)
    check["weights"] = {"pre-game number": round(float(m.b), 3), **{c: round(float(w), 3) for c, w in zip(X, m.w)}}
    return m, sc, X, check


def describe(r, c, sport_text):
    """Plain words for one factor pushing toward the underdog in game row r."""
    f, d = r.fav, r.dog
    pre = "h_" if r.fav == r.home else "a_"
    dpre = "a_" if pre == "h_" else "h_"
    if c == "rest":
        return f"Rest: {d} {r[dpre + 'rest']:.0f} days off vs {f} {r[pre + 'rest']:.0f}"
    if c == "fatigue":
        return f"Fatigue: {f} playing game {int(r[pre + 'fatigue']) + 1} in 5 days"
    if c == "momentum":
        return f"Momentum: {d} {r[dpre + 'momentum']:+.1f} vs its season average lately, {f} {r[pre + 'momentum']:+.1f}"
    if c == "clutch":
        return (f"Clutch: {d} {int(r[dpre + 'clutch_w'])}-{int(r[dpre + 'clutch_n'] - r[dpre + 'clutch_w'])} in close games, "
                f"{f} {int(r[pre + 'clutch_w'])}-{int(r[pre + 'clutch_n'] - r[pre + 'clutch_w'])}")
    if c == "grit":
        return f"Grit: {d} answers losses better than {f}"
    if c == "volatility":
        return f"Volatility: {d}'s results swing widely (±{r.volatility:.0f})"
    if c == "sos_form":
        x, y = r[dpre + "sos_form"], r[pre + "sos_form"]
        return (f"Form vs schedule: lately {d} {x:+.1f} a game vs what its opponents' strength predicted, {f} {y:+.1f}"
                if x - y >= 0.05 else "")
    if c == "steps_up":
        n = int(r[dpre + "n_stronger"])
        return (f"Steps up: {d} beats expectations by {r.steps_up:.1f} a game against stronger teams ({n} games)"
                if n and r.steps_up >= 0.05 else "")
    if c == "plays_down":
        n = int(r[pre + "n_weaker"])
        return (f"Plays down: {f} falls {-r.plays_down:.1f} a game short of expectations against weaker teams ({n} games)"
                if n and r.plays_down <= -0.05 else "")
    if c == "h2h":
        return f"Head-to-head: {r.home} {r.h2h_rec} vs {r.away} in recent meetings" if r.h2h_rec else ""
    return sport_text.get(c, lambda r: c)(r)


def watch(g, model, sc, X, sport_text=None, top=3, watch_min=WATCH_MIN):
    """Upcoming games with the bot's upset chance, the call and the reasons."""
    up = g[~g.played.astype(bool) & g.p_home.notna()].copy()
    if up.empty:
        return up
    if X:
        up[X] = up[X].fillna(0)
    if model is None:
        up["p_fav_bot"] = up.p_fav
        contrib = np.zeros((len(up), len(X)))
    else:
        xs = sc.transform(up[X]) if X else np.zeros((len(up), 0))
        up["p_fav_bot"] = model.proba(up.z.values, xs)
        contrib = xs * model.w  # log-odds pushed toward the favourite by each factor
    up["p_dog_base"], up["p_dog_bot"] = 1 - up.p_fav, 1 - up.p_fav_bot
    gain = up.p_dog_bot - up.p_dog_base
    up["call"] = np.where(up.p_dog_bot >= 0.5, "Upset pick",
                          np.where((up.p_dog_bot >= watch_min) & (gain >= WATCH_GAIN), "Upset watch", ""))
    why = []
    for i, r in enumerate(up.itertuples(index=False)):
        r = pd.Series(r._asdict())
        order = np.argsort(contrib[i])  # most negative (pushing toward the underdog) first
        words = [describe(r, X[j], sport_text or {}) for j in order if contrib[i][j] < -0.04]
        words = [w for w in words if w][:top]
        why.append("; ".join(w for w in words if w))
    up["why"] = why
    return up


def tab(up, record, sport, tip_col="tip", base_name="Market", watch_min=WATCH_MIN, max_rows=40, prefix=""):
    """The Upset Watch tab: upcoming games (calls first, then by upset chance), then the graded record. base_name says where the
    pre-game number comes from (the market's line or the bot's own model)."""
    if up is None or not len(up):
        rows = [{"Section": "Upcoming", "Game": "No upcoming games with a pre-game number right now."}]
    else:
        u = up.assign(_k=up.call.map({"Upset pick": 0, "Upset watch": 1}).fillna(2)).sort_values(["_k", "p_dog_bot"], ascending=[True, False])
        u = u[(u._k < 2) | (np.arange(len(u)) < max_rows)]
        rows = [{"Section": "Upcoming", "Tip (CT)": r.get(tip_col, r.date), "Game": f"{r.away} at {r.home}", "Favourite": r.fav,
                 "Underdog": r.dog, "Pre-game upset %": round(100 * r.p_dog_base, 1), "Bot upset %": round(100 * r.p_dog_bot, 1),
                 "Call": r.call, "Why": r.why} for r in (pd.Series(x._asdict()) for x in u.itertuples(index=False))]
    rows += record
    rows.append({"Section": "How it learned", "Game": f"Pre-game upset % comes from {base_name}",
                 "Why": "Upset pick: the bot makes the underdog the likelier winner. Upset watch: the bot gives the underdog at least "
                        f"{100 * watch_min:.0f}% and {100 * WATCH_GAIN:.0f}+ points more than the pre-game number."})
    out = pd.DataFrame(rows)
    if prefix:
        out["Section"] = prefix + " " + out.Section.str.lower()
    return out


def log_and_grade(path, sport, up, finished, stamp):
    """Remember each upcoming game's first call; grade from finished games {game_id: (home, hs, as_)}.
    Returns (log, record rows for the tab)."""
    path = Path(path)
    log = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=LOG_COLS)
    have = set(log.game_id.astype(str))
    if up is not None and len(up):
        new = [{"sport": sport, "game_id": str(r.game_id), "date": str(r.date), "favourite": r.fav, "underdog": r.dog,
                "p_dog_base": round(float(r.p_dog_base), 4), "p_dog_bot": round(float(r.p_dog_bot), 4), "call": r.call, "why": r.why,
                "first_logged": stamp, "dog_won": np.nan} for r in up.itertuples() if str(r.game_id) not in have]
        if new:
            log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    for i, r in log[log.dog_won.isna()].iterrows():
        f = finished.get(str(r.game_id))
        if f is None:
            continue
        winner_home, hs, as_ = f
        if hs == as_:
            log.loc[i, "dog_won"] = 0.0  # a draw is no upset
            continue
        winner = winner_home if hs > as_ else None
        log.loc[i, "dog_won"] = float((winner == r.underdog) if winner else (r.favourite == winner_home))
    log.to_csv(path, index=False, compression="gzip")
    if up is not None:  # the current call on every upcoming game (the log keeps the first, for honest grading)
        cur = pd.DataFrame([{"sport": sport, "game_id": str(r.game_id), "date": str(r.date), "favourite": r.fav, "underdog": r.dog,
                             "p_dog_base": round(float(r.p_dog_base), 4), "p_dog_bot": round(float(r.p_dog_bot), 4), "call": r.call,
                             "why": r.why, "as_of": stamp} for r in up.itertuples()], columns=LOG_COLS[:9] + ["as_of"])
        cur.to_csv(path.with_name(path.name.replace("upset_log", "upset_latest")), index=False, compression="gzip")
    g = log[log.dog_won.notna()]
    rec = []
    for call in ("Upset pick", "Upset watch"):
        d = g[g.call == call]
        if len(d):
            rec.append({"Section": "Record", "Game": f"{call}s graded", "Favourite": f"{len(d)} games",
                        "Underdog": f"{int(d.dog_won.sum())} upsets ({100 * d.dog_won.mean():.0f}%)",
                        "Pre-game upset %": round(100 * d.p_dog_base.mean(), 1), "Bot upset %": round(100 * d.p_dog_bot.mean(), 1),
                        "Why": "upsets that happened vs the average chance the pre-game number and the bot gave them"})
    d = g[g.call.fillna("") == ""]
    if len(d):
        rec.append({"Section": "Record", "Game": "Games not called", "Favourite": f"{len(d)} games",
                    "Underdog": f"{int(d.dog_won.sum())} upsets ({100 * d.dog_won.mean():.0f}%)",
                    "Pre-game upset %": round(100 * d.p_dog_base.mean(), 1), "Bot upset %": round(100 * d.p_dog_bot.mean(), 1)})
    if not rec:
        rec.append({"Section": "Record", "Game": "No calls graded yet: the record fills in as games finish."})
    return log, rec


def check_rows(check, sport):
    """Rows for the tab saying what the factor model learned and how it did on the season it did not train on."""
    out = []
    if "logloss_pregame" in check:
        better = check["logloss_with_factors"] < check["logloss_pregame"]
        out.append({"Section": "How it learned", "Game": f"Checked on the {check['checked_on_season']} season ({check['check_games']} games)",
                    "Favourite": f"log loss {check['logloss_with_factors']} with factors vs {check['logloss_pregame']} pre-game number alone",
                    "Underdog": "factors helped" if better else "factors did not beat the pre-game number: treat calls as a watch list only",
                    "Why": (f"games it would have called: {check['flagged_in_check']}, upsets among them {check['flagged_upset_pct']}% "
                            f"(pre-game number gave them {check['flagged_pregame_pct']}%); all underdogs at "
                            f"{100 * check['watch_min']:.0f}%+ pre-game: {check['pregame_dog_38_upset_pct']}% upsets")})
    elif check.get("note"):
        out.append({"Section": "How it learned", "Game": check["note"]})
    if check.get("schedule_factors"):
        out.append({"Section": "How it learned", "Game": "Schedule-strength factors (form vs schedule, steps up, plays down)",
                    "Why": check["schedule_factors"]})
    if check.get("weights"):
        w = {k: v for k, v in check["weights"].items() if k != "pre-game number"}
        top = sorted(w.items(), key=lambda kv: -abs(kv[1]))[:6]
        out.append({"Section": "How it learned", "Game": "Biggest factors (positive helps the favourite)",
                    "Why": ", ".join(f"{LABEL.get(k, k)} {v:+.2f}" for k, v in top)})
    return out


def save_check(path, check):
    Path(path).write_text(json.dumps(check, indent=1, default=float))


def safe(build, *args, label="Upset Watch", **kw):
    """Run a sport's Upset Watch (or Player Watch) build; a failure leaves a one-line tab instead of stopping the bot's run."""
    try:
        return build(*args, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"{label}: skipped ({type(e).__name__}: {e})")
        return pd.DataFrame({"Section": ["Upcoming"], "Game": [f"{label} could not run this time ({type(e).__name__}); it retries next run."]})
