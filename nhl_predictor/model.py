"""Player model: per-stat projections from four learners (gradient boosting, random forest, XGBoost, their average),
the best chosen on the EARLIER season, outcome distributions, back-test, and projections for upcoming games.

Back-test (games the model never saw):
  calibration  train on 2024-25, score 2025-26   -> choose the learner and fit each stat's outcome distribution
  evaluation   train on 2024-26, score 2026-27   -> the accuracy numbers on the Backtest tab
Production projections train on every finished game and reuse the evaluation distributions."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from config import COUNT_STATS, CURRENT_SEASON, GOALIE_STATS, MIN_TOI, PROCESSED, STATS
from core.distributions import choose_dispersion, quantile

GBM = dict(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=7)
RF = dict(n_estimators=100, min_samples_leaf=40, max_features=0.4, max_samples=0.3, n_jobs=-1, random_state=7)
XGB = dict(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, min_child_weight=30,
           reg_lambda=2.0, n_jobs=-1, random_state=7, tree_method="hist")
METHODS = ("hgb", "rf", "xgb", "ensemble")
X = ["form_toi", "form_sog", "form_goals", "form_ast", "form_pts", "form_hits", "form_blk", "form_saves",
     "form_shots_against", "last5_toi", "last5_sog", "last5_pts", "last5_saves", "is_d", "home", "player_rest_days",
     "games_missed", "rest_days", "b2b", "opp_rest_days", "opp_b2b", "team_form_gf", "team_form_ga", "team_form_sf",
     "team_form_sa", "opp_form_gf", "opp_form_ga", "opp_form_sf", "opp_form_sa", "season_games", "career_games"]


# Play style vs the defence (core.matchup): each skater's role from his own recent numbers (defenceman; forwards split into
# shooters = top third in shots per minute, grinders = top third in hits per minute, otherwise forward), and how tonight's opponent
# has done against that role (stat above or below those players' own norms, before the game). Tried per stat in the back-test and
# kept only where it lowered the error on the earlier season.
MATCHUP_STATS = ["sog", "pts", "goals", "ast", "hits", "blk"]


def roles(p):
    ft = p.form_toi.where(p.form_toi > 0)
    sr, hr = p.form_sog / ft, p.form_hits / ft
    fwd = (p.pos != "G") & (p.is_d == 0) & (p.form_toi >= 10)
    qs, qh = sr[fwd].quantile(0.67), hr[fwd].quantile(0.67)
    return pd.Series(np.where(p.pos == "G", "goalie", np.where(p.is_d == 1, "defenceman", np.where(
        sr >= qs, "shooter", np.where(hr >= qh, "grinder", "forward")))), index=p.index)


def add_matchup(p):
    from core.matchup import defence_vs_role
    played = p.played.astype(str).isin(["True", "1", "1.0"]) & (p.pos != "G")
    p = p.copy()
    p["role"] = roles(p)
    v = defence_vs_role(p, MATCHUP_STATS, p.role, played, minutes="toi", form_min="form_toi", halflife=30, prior=30, min_minutes=5)
    for s in MATCHUP_STATS:
        p[f"mu_{s}"] = v[f"dvr_{s}"].where(p.pos != "G", 0.0)
    return p


def cols_for(stat, dists=None, use=None):
    """The feature list for a stat: X, plus its matchup column where the back-test kept it."""
    if use is None:
        use = bool((dists or {}).get("_matchup", {}).get(stat, False))
    return X + [f"mu_{stat}"] if use and stat in MATCHUP_STATS else X


def load():
    return add_matchup(pd.read_csv(PROCESSED / "player_games.csv", low_memory=False))


def baseline(df, stat):
    """The 'recent average' a bettor would use: the player's exponentially weighted average."""
    return df[f"form_{stat}"]


def pool(p, stat):
    """Rows that belong to a stat: goalies for saves, regular skaters for the rest."""
    if stat in GOALIE_STATS:
        return p[(p.pos == "G") & (p.career_games >= 3)]
    return p[(p.pos != "G") & (p.form_toi >= MIN_TOI - 2) & (p.career_games >= 5)]


def trainable(p, stat):
    return pool(p[p.played == True], stat)  # noqa: E712


class Fitted:
    def __init__(self, rows, stat, method="hgb", cols=None):
        self.cols = [c for c in (cols or X) if rows[c].notna().any()]
        x, y = rows[self.cols], rows[stat]
        self.ms = []
        if method in ("hgb", "ensemble"):
            self.ms.append(HistGradientBoostingRegressor(**GBM).fit(x, y))
        if method in ("rf", "ensemble"):
            self.ms.append(make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(**RF)).fit(x, y))
        if method in ("xgb", "ensemble"):
            self.ms.append(XGBRegressor(**XGB).fit(x, y))

    def predict(self, df):
        return np.mean([m.predict(df[self.cols]) for m in self.ms], axis=0)


def beats_average(te, mu, stat):
    y = te[stat].values
    base = baseline(te, stat)
    diff = np.abs(base.fillna(base.mean()).values - y) - np.abs(mu - y)
    return float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if diff.std() > 0 else 0.0


def all_methods(rows, stat, season, cols=None):
    """Out-of-sample predictions for a season from every learner (the average reuses the other three)."""
    tr, te = rows[rows.season < season], rows[rows.season == season]
    preds = {m: Fitted(tr, stat, m, cols).predict(te).clip(0) for m in ("hgb", "rf", "xgb")}
    preds["ensemble"] = np.mean([preds["hgb"], preds["rf"], preds["xgb"]], axis=0)
    return te, preds


def backtest(p):
    report, dists, methods, held, matchup = [], {}, {}, {}, {}
    for stat in STATS:
        rows = trainable(p, stat)
        use_mu, mu_gain = False, np.nan
        if stat in MATCHUP_STATS:  # kept only if it lowers the error on the EARLIER season (paired t of at least 2)
            def err(season, cols):
                tr, te = rows[rows.season < season], rows[rows.season == season]
                return np.abs(Fitted(tr, stat, "hgb", cols).predict(te).clip(0) - te[stat].values)
            a, b = err(CURRENT_SEASON - 1, X), err(CURRENT_SEASON - 1, cols_for(stat, use=True))
            dm = a - b
            use_mu = bool(dm.mean() > 0 and dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) >= 2)
            a, b = err(CURRENT_SEASON, X), err(CURRENT_SEASON, cols_for(stat, use=True))
            mu_gain = float(100 * (a.mean() - b.mean()) / a.mean())
        matchup[stat] = use_mu
        cols = cols_for(stat, use=use_mu)
        cal_te, cal = all_methods(rows, stat, CURRENT_SEASON - 1, cols)
        ev, evs = all_methods(rows, stat, CURRENT_SEASON, cols)
        best = min(METHODS, key=lambda k: np.mean(np.abs(cal[k] - cal_te[stat].values)))
        cal_mu, ev_mu = cal[best], evs[best]
        use_model = beats_average(cal_te, cal_mu, stat) >= 2
        model_mu = ev_mu
        if not use_model:
            cal_mu = baseline(cal_te, stat).fillna(cal_te[stat].mean()).values
            ev_mu = baseline(ev, stat).fillna(ev[stat].mean()).values
        mae = {k: float(np.mean(np.abs(evs[k] - ev[stat].values))) for k in METHODS}
        y, base = ev[stat].values, baseline(ev, stat)
        absb = np.abs(base.fillna(base.mean()).values - y)
        diff = absb - np.abs(model_mu - y)
        disp, probs = choose_dispersion(stat in COUNT_STATS and stat not in GOALIE_STATS, cal_mu, cal_te[stat].values, ev_mu, y, base)
        center, scale = disp.params(ev_mu)
        lo, hi = quantile(disp.dist, center, scale, -1.2816), quantile(disp.dist, center, scale, 1.2816)
        report.append({"stat": STATS[stat], "source": "model" if use_model else "recent average", "method": best,
                       **{f"mae_{k}": v for k, v in mae.items()}, "games": len(ev),
                       "mae_model": float(np.mean(np.abs(model_mu - y))), "mae_recent_average": float(np.mean(absb)),
                       "gain_pct": float(100 * (np.mean(absb) - np.mean(np.abs(model_mu - y))) / np.mean(absb)),
                       "t_vs_average": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))),
                       "inside_80pct_range": float(np.mean((y >= lo) & (y <= hi))), "dist": disp.dist,
                       "matchup_used": use_mu, "matchup_gain_pct": mu_gain,
                       "confident_picks": probs["confident_picks"], "confident_hit_rate": probs["confident_hit_rate"]})
        dists[stat] = (disp, use_model)
        methods[stat] = best
        held[stat] = {"cal_ix": cal_te.index.values, "cal_mu": cal_mu, "ev_ix": ev.index.values, "ev_mu": ev_mu}
        print(f"  back-test {STATS[stat]}: {best}, {'model' if use_model else 'recent average'}", flush=True)
    dists["_methods"], dists["_held"], dists["_matchup"] = methods, held, matchup
    return pd.DataFrame(report), dists


def project(p, dists):
    """Projections (with 10th-90th percentile range) for every upcoming player row."""
    fut = p[p.played == False].copy()  # noqa: E712
    out = fut[["game_id", "date", "player_id", "name", "pos", "team", "opp", "home", "role"] + [f"mu_{s}" for s in MATCHUP_STATS] + ["form_toi", "rest_days", "b2b",
               "player_rest_days", "games_missed"]].copy()
    for stat in STATS:
        disp, use_model = dists[stat]
        rows = trainable(p, stat)
        mine = fut.pos.eq("G") if stat in GOALIE_STATS else fut.pos.ne("G")
        mu = np.full(len(fut), np.nan)
        if mine.any():
            f = fut[mine]
            mu[mine.values] = (Fitted(rows, stat, dists["_methods"][stat], cols_for(stat, dists)).predict(f).clip(0) if use_model
                               else baseline(f, stat).fillna(rows[stat].mean()).values)
        center, scale = disp.params(np.nan_to_num(mu))
        out[stat], out[f"{stat}_center"], out[f"{stat}_scale"], out[f"{stat}_dist"] = mu, center, scale, disp.dist
        out[f"{stat}_p10"] = np.where(mine, quantile(disp.dist, center, scale, -1.2816), np.nan)
        out[f"{stat}_p90"] = np.where(mine, quantile(disp.dist, center, scale, 1.2816), np.nan)
    return out
