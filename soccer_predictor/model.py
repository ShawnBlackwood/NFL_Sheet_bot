"""Goals model: each team gets an attack and a defence strength, plus one home advantage per league, fitted by weighted Poisson
regression on that league's results (recent games count more). A match's two expected-goals figures give every score's chance, and from
those the spread (goal line) and team-total chances.

Picks: on each match the bot names one spread side and one team-total side - the most likely one whose chance is between PICK_MIN and
PICK_MAX (sure things below about -400 pay too little to be worth listing)."""
import math

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from config import HALF_LIFE_DAYS, RIDGE, SHRINK

MAX_GOALS = 12
SPREAD_LINES = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
TT_LINES = [0.5, 1.5, 2.5, 3.5]
PICK_MIN, PICK_MAX = 0.55, 0.80


def finished(m):
    d = m[(m.completed.astype(str) == "True") & m.hs.notna() & m.as_.notna()].copy()
    d["hs"], d["as_"] = d.hs.astype(int), d.as_.astype(int)
    d["date"] = pd.to_datetime(d.date, utc=True)
    return d


def fit(results, league, asof):
    """A function (home, away) -> (expected home goals, expected away goals), from this league's results before `asof`."""
    d = results[(results.league == league) & (results.date < asof)]
    if len(d) < 30:
        return None
    teams = sorted(set(d.home) | set(d.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    X, y, w = [], [], []
    for r in d.itertuples():
        wt = 0.5 ** ((asof - r.date).days / HALF_LIFE_DAYS)
        for att, de, home, g in ((r.home, r.away, 1, r.hs), (r.away, r.home, 0, r.as_)):
            v = np.zeros(2 * n + 1)
            v[ix[att]], v[n + ix[de]], v[2 * n] = 1, 1, home
            X.append(v), y.append(g), w.append(wt)
    pr = PoissonRegressor(alpha=RIDGE, max_iter=3000).fit(np.array(X), np.array(y), sample_weight=np.array(w))
    recent = d[d.date > asof - pd.Timedelta(days=365)]
    mean_h, mean_a = recent.hs.mean(), recent.as_.mean()

    def lam(home, away):
        out = []
        for att, de, h, mean in ((home, away, 1, mean_h), (away, home, 0, mean_a)):
            v = np.zeros(2 * n + 1)
            if att in ix:
                v[ix[att]] = 1
            if de in ix:
                v[n + ix[de]] = 1
            v[2 * n] = h
            raw = float(pr.predict(v[None])[0])
            out.append(raw ** (1 - SHRINK) * mean ** SHRINK)
        return tuple(out)
    return lam


def score_grid(lh, la):
    g = np.arange(MAX_GOALS + 1)
    return np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))


def probs(lh, la):
    """Every spread and team-total chance for one match."""
    M = score_grid(lh, la)
    diff = np.subtract.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))  # home - away
    p = {"home_win": M[diff > 0].sum(), "draw": M[diff == 0].sum(), "away_win": M[diff < 0].sum()}
    for L in SPREAD_LINES:
        p[f"home {L:+g}"] = M[diff + L > 0].sum()
        p[f"away {L:+g}"] = M[-diff + L > 0].sum()
    for side, lam in (("home", lh), ("away", la)):
        for L in TT_LINES:
            over = 1 - poisson.cdf(math.floor(L), lam)
            p[f"{side} o{L}"], p[f"{side} u{L}"] = over, 1 - over
    p["total_mean"] = lh + la
    return p


def fair_spread(p):
    """The home side's goal line (half-goal steps) whose cover chance is closest to 50%."""
    return min(SPREAD_LINES, key=lambda L: abs(p[f"home {L:+g}"] - 0.5))


def pick(p, kind):
    """(key, chance) of the strongest side inside [PICK_MIN, PICK_MAX], or (None, nan)."""
    keys = [k for k in p if (kind == "spread" and k.split()[0] in ("home", "away") and k.split()[-1][0] in "+-")
            or (kind == "tt" and k.split()[-1][0] in "ou")]
    ok = [(p[k], k) for k in keys if PICK_MIN <= p[k] <= PICK_MAX]
    if not ok:
        return None, float("nan")
    pr, k = max(ok)
    return k, pr


def grade(key, hs, as_):
    """True/False for a pick key ('home -0.5', 'away o1.5', ...) given the final score."""
    side, bet = key.split()
    mine, theirs = (hs, as_) if side == "home" else (as_, hs)
    if bet[0] in "+-":
        return mine - theirs + float(bet) > 0
    line = float(bet[1:])
    return mine > line if bet[0] == "o" else mine < line


def backtest(results, league, start="2026-09-01"):
    """Weekly refits from `start`: every later match predicted before it was played. Returns one row per graded team or pick."""
    rows = []
    end = results.date.max()
    for wk in pd.date_range(pd.Timestamp(start, tz="UTC"), end, freq="7D"):
        test = results[(results.league == league) & (results.date >= wk) & (results.date < wk + pd.Timedelta(days=7))]
        if test.empty:
            continue
        lam = fit(results, league, wk)
        if lam is None:
            continue
        base = results[(results.league == league) & (results.date < wk) & (results.date > wk - pd.Timedelta(days=365))]
        bh, ba = base.hs.mean(), base.as_.mean()
        for r in test.itertuples():
            lh, la = lam(r.home, r.away)
            p = probs(lh, la)
            row = {"league": league, "xg_home": lh, "xg_away": la, "hs": r.hs, "as_": r.as_,
                   "ll": -poisson.logpmf(r.hs, lh) - poisson.logpmf(r.as_, la),
                   "ll_base": -poisson.logpmf(r.hs, bh) - poisson.logpmf(r.as_, ba)}
            for kind in ("spread", "tt"):
                k, pr = pick(p, kind)
                row[f"{kind}_p"] = pr
                row[f"{kind}_pick"] = k
                row[f"{kind}_hit"] = grade(k, r.hs, r.as_) if k else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def label(key, home, away):
    """'Arsenal -0.5', 'Fulham Over 1.5 goals'."""
    side, bet = key.split()
    team = home if side == "home" else away
    if bet[0] in "+-":
        return f"{team} {bet}"
    return f"{team} {'Over' if bet[0] == 'o' else 'Under'} {bet[1:]} goals"
