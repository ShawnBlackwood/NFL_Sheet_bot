"""Model: per-stat gradient-boosted projections, outcome distributions, back-test, and projections
for upcoming games.

Back-test (all on games the model never saw):
  calibration  train on 2024-25, score 2025-26   -> fit each stat's outcome distribution
  evaluation   train on 2024-26, score 2026-27   -> the accuracy numbers on the Backtest tab
Production projections train on every finished game and reuse the evaluation distributions.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from config import COUNT_STATS, CURRENT_SEASON, MIN_ROTATION_MINUTES, PROCESSED, STATS
from core.distributions import choose_dispersion, quantile

GBM = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=25, l2_regularization=1.0, random_state=7)
FORM_STATS = ["min", "pts", "reb", "ast", "tpm", "stl", "blk", "tov", "fga", "fta", "starter", "pra"]
X = (["form_" + c for c in FORM_STATS] + ["last5_min", "last5_pts", "last5_reb", "last5_ast", "home", "starter_last",
     "player_rest_days", "games_missed", "rest_days", "b2b", "opp_rest_days", "opp_b2b", "exp_margin", "total_line",
     "implied_pts", "team_form_pts", "team_form_allowed", "team_form_total", "opp_form_allowed", "opp_form_scored",
     "opp_form_total", "season_games", "career_games",
     # Teammates missing from the game: recent production of absent regulars (usage that moves to others)
     "abs_pts", "abs_ast", "abs_reb", "abs_min", "abs_fga", "abs_n", "abs_top_pts"])
NO_REST = [c for c in X if c not in ("player_rest_days", "games_missed", "rest_days", "b2b", "opp_rest_days", "opp_b2b")]
NO_ABS = [c for c in X if not c.startswith("abs_")]


def load():
    p = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    return p


PARTS = {"pr": ("pts", "reb"), "pa": ("pts", "ast"), "ra": ("reb", "ast"), "stocks": ("stl", "blk")}


def baseline(df, stat):
    """The 'recent average' a bettor would use: the player's exponentially weighted average (sum of parts for combos)."""
    if stat in PARTS:
        a, b = PARTS[stat]
        return df[f"form_{a}"] + df[f"form_{b}"]
    return df[f"form_{stat}"]


def beats_average(te, mu, stat):
    """Paired t-statistic of the model's error vs the baseline's error (positive = model better)."""
    y = te[stat].values
    base = baseline(te, stat)
    diff = np.abs(base.fillna(base.mean()).values - y) - np.abs(mu - y)
    return float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if diff.std() > 0 else 0.0


def trainable(p):
    return p[(p.played == True) & (p.form_min >= MIN_ROTATION_MINUTES - 2) & (p.career_games >= 5)]  # noqa: E712


class Fitted:
    """A booster plus the columns it was trained on (columns with no data in the training rows are dropped,
    e.g. betting lines for the 2024-25 season)."""

    def __init__(self, rows, stat, cols):
        self.cols = [c for c in cols if rows[c].notna().any()]
        self.m = HistGradientBoostingRegressor(**GBM).fit(rows[self.cols], rows[stat])

    def predict(self, df):
        return self.m.predict(df[self.cols])


def fit(rows, stat, cols=X):
    return Fitted(rows, stat, cols)


def oos(rows, stat, season, cols=X):
    tr, te = rows[rows.season < season], rows[rows.season == season]
    mu = fit(tr, stat, cols).predict(te).clip(0)
    return te, mu


def backtest(p):
    rows = trainable(p)
    report, dists = [], {}
    for stat in STATS:
        cal_te, cal_mu = oos(rows, stat, CURRENT_SEASON - 1)
        ev, ev_mu = oos(rows, stat, CURRENT_SEASON)
        # Use the model for a stat only if it clearly beat the recent average on the EARLIER season.
        use_model = beats_average(cal_te, cal_mu, stat) >= 2
        ev_mu_model = ev_mu
        if not use_model:
            cal_mu = baseline(cal_te, stat).fillna(cal_te[stat].mean()).values
            ev_mu = baseline(ev, stat).fillna(ev[stat].mean()).values
        ev_nr = fit(rows[rows.season < CURRENT_SEASON], stat, NO_REST).predict(ev).clip(0)
        ev_na = fit(rows[rows.season < CURRENT_SEASON], stat, NO_ABS).predict(ev).clip(0)
        err_a, err_m = np.abs(ev_na - ev[stat].values), np.abs(ev_mu_model - ev[stat].values)
        d_a = err_a - err_m
        disp, probs = choose_dispersion(stat in COUNT_STATS, cal_mu, cal_te[stat].values, ev_mu, ev[stat].values,
                                        baseline(ev, stat))
        center, scale = disp.params(ev_mu)
        lo, hi = quantile(disp.dist, center, scale, -1.2816), quantile(disp.dist, center, scale, 1.2816)
        y = ev[stat].values
        base = baseline(ev, stat)
        absb = np.abs(base.fillna(base.mean()).values - y)
        diff = absb - np.abs(ev_mu - y)
        report.append({"stat": STATS[stat], "source": "model" if use_model else "recent average", "games": len(ev), "mae_model": float(np.mean(np.abs(ev_mu - y))),
                       "mae_recent_average": float(np.mean(absb)),
                       "gain_pct": float(100 * (np.mean(absb) - np.mean(np.abs(ev_mu - y))) / np.mean(absb)),
                       "t_vs_average": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))),
                       "rest_gain_pct": float(100 * (np.mean(np.abs(ev_nr - y)) - np.mean(np.abs(ev_mu_model - y))) / np.mean(np.abs(ev_nr - y))),
                       "teammate_gain_pct": float(100 * (err_a.mean() - err_m.mean()) / err_a.mean()),
                       "teammate_t": float(d_a.mean() / (d_a.std(ddof=1) / np.sqrt(len(d_a)))),
                       "inside_80pct_range": float(np.mean((y >= lo) & (y <= hi))), "dist": disp.dist,
                       "confident_picks": probs["confident_picks"], "confident_hit_rate": probs["confident_hit_rate"]})
        dists[stat] = (disp, use_model)
    return pd.DataFrame(report), dists


def project(p, dists):
    """Projections (with 10th-90th percentile range) for every upcoming rotation player."""
    rows = trainable(p)
    fut = p[p.played == False].copy()  # noqa: E712
    out = fut[["game_id", "date", "player_id", "player", "team", "opp", "home", "form_min", "last5_min", "starter_last",
               "player_rest_days", "games_missed", "rest_days", "b2b", "exp_margin", "total_line"]].copy()
    for stat in STATS:
        disp, use_model = dists[stat]
        mu = (fit(rows, stat).predict(fut).clip(0) if use_model
              else baseline(fut, stat).fillna(rows[stat].mean()).values)
        center, scale = disp.params(mu)
        out[stat] = mu
        out[f"{stat}_center"], out[f"{stat}_scale"], out[f"{stat}_dist"] = center, scale, disp.dist
        out[f"{stat}_p10"] = quantile(disp.dist, center, scale, -1.2816)
        out[f"{stat}_p90"] = quantile(disp.dist, center, scale, 1.2816)
    return out
