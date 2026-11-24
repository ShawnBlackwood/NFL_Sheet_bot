"""Team model: expected goals for each side (gradient boosting + XGBoost with a Poisson loss, averaged), turned into a
win chance, a total-goals distribution and a goal spread by exact Poisson maths, then compared with Polymarket's
moneylines and totals. Back-test: train on earlier seasons, score 2026-27 games the model never saw."""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from config import CURRENT_SEASON, PROCESSED

SIDE = ["form_gf", "form_ga", "form_sf", "form_sa", "rest_days", "b2b"]
MAXG = 14


def frame(tg):
    h, a = tg[tg.home == 1], tg[tg.home == 0]
    f = h[["game_id", "date", "season", "team", "opp", "played", "gf", "ga"] + SIDE].merge(
        a[["game_id"] + SIDE], on="game_id", suffixes=("_h", "_a"))
    return f.rename(columns={"team": "home", "opp": "away", "gf": "hg", "ga": "ag"})


def cols():
    return [c + "_h" for c in SIDE] + [c + "_a" for c in SIDE]


def fit_predict(tr, te):
    """Expected (home goals, away goals) for the rows of te."""
    out = []
    for target in ("hg", "ag"):
        a = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.04, max_iter=150,
                                          min_samples_leaf=40, l2_regularization=2.0, random_state=7).fit(tr[cols()], tr[target])
        b = XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8,
                         min_child_weight=30, reg_lambda=3.0, n_jobs=-1, random_state=7, tree_method="hist").fit(tr[cols()], tr[target])
        out.append((a.predict(te[cols()]) + b.predict(te[cols()])) / 2)
    return out


def grid(lh, la):
    g = np.arange(MAXG + 1)
    return poisson.pmf(g[None, :, None], np.asarray(lh)[:, None, None]) * poisson.pmf(g[None, None, :], np.asarray(la)[:, None, None])


def win_prob(lh, la):
    """P(home wins): regulation win plus half of the ties (decided in overtime or a shootout)."""
    pm = grid(lh, la)
    i, j = np.indices((MAXG + 1, MAXG + 1))
    return pm[:, i > j].sum(1) + 0.5 * pm[:, i == j].sum(1)


def total_over(lh, la, line):
    return 1 - poisson.cdf(np.floor(line), np.asarray(lh) + np.asarray(la))


def backtest():
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    f = frame(tg)
    done = f[f.played == True].dropna(subset=cols() + ["hg", "ag"])  # noqa: E712
    tr, te = done[done.season < CURRENT_SEASON], done[done.season == CURRENT_SEASON]
    lh, la = fit_predict(tr, te)
    won = (te.hg > te.ag).astype(float).values
    p = np.clip(win_prob(lh, la), 0.03, 0.97)
    base_p = float((tr.hg > tr.ag).mean())
    ll = lambda q: float(-np.mean(won * np.log(q) + (1 - won) * np.log(1 - q)))  # noqa: E731
    tot = (te.hg + te.ag).values
    row = {"games": len(te), "winner_right_pct": float(100 * np.mean((p > 0.5) == (won == 1))),
           "home_team_always_pct": float(100 * np.mean(won == 1)), "brier_bot": float(np.mean((p - won) ** 2)),
           "brier_home_rate": float(np.mean((base_p - won) ** 2)), "logloss_bot": ll(p), "logloss_home_rate": ll(np.full(len(te), base_p)),
           "total_mae_bot": float(np.mean(np.abs(lh + la - tot))),
           "total_mae_league_avg": float(np.mean(np.abs((tr.hg + tr.ag).mean() - tot)))}
    print(f"  team model: {row['winner_right_pct']:.1f}% winners, Brier {row['brier_bot']:.4f} vs {row['brier_home_rate']:.4f}")
    return pd.DataFrame([row])


def project(tg):
    f = frame(tg)
    done = f[f.played == True].dropna(subset=cols() + ["hg", "ag"])  # noqa: E712
    up = f[f.played == False].copy()  # noqa: E712
    if up.empty:
        return up
    up["lam_home"], up["lam_away"] = fit_predict(done, up)
    up["p_home"] = win_prob(up.lam_home.values, up.lam_away.values)
    up["exp_total"] = up.lam_home + up.lam_away
    return up
