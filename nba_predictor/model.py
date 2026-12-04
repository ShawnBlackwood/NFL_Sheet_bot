"""Model: per-stat gradient-boosted projections, outcome distributions, back-test, and projections
for upcoming games.

Back-test (all on games the model never saw):
  calibration  train on 2024-25, score 2025-26   -> fit each stat's outcome distribution
  evaluation   train on 2024-26, score 2026-27   -> the accuracy numbers on the Backtest tab
Production projections train on every finished game and reuse the evaluation distributions.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from config import COUNT_STATS, CURRENT_SEASON, MIN_ROTATION_MINUTES, PROCESSED, STATS
from core.distributions import choose_dispersion, quantile

GBM = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=25, l2_regularization=1.0, random_state=7)
RF = dict(n_estimators=100, min_samples_leaf=25, max_features=0.4, n_jobs=-1, random_state=7)
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, min_child_weight=20,
           reg_lambda=2.0, n_jobs=-1, random_state=7, tree_method="hist")
METHODS = ("hgb", "rf", "xgb", "ensemble")
FORM_STATS = ["min", "pts", "reb", "ast", "tpm", "stl", "blk", "tov", "fga", "fta", "starter", "pra"]
X = (["form_" + c for c in FORM_STATS] + ["last5_min", "last5_pts", "last5_reb", "last5_ast", "home", "starter_last",
     "player_rest_days", "games_missed", "rest_days", "b2b", "opp_rest_days", "opp_b2b", "exp_margin", "total_line",
     "implied_pts", "team_form_pts", "team_form_allowed", "team_form_total", "opp_form_allowed", "opp_form_scored",
     "opp_form_total", "season_games", "career_games",
     # Teammates missing from the game: recent production of absent regulars (usage that moves to others)
     "abs_pts", "abs_ast", "abs_reb", "abs_min", "abs_fga", "abs_n", "abs_top_pts",
     # History against tonight's opponent (previous 5 meetings)
     "vs_min", "vs_pts", "vs_reb", "vs_ast", "vs_n", "vs_pts_diff", "vs_reb_diff", "vs_ast_diff"])
NO_REST = [c for c in X if c not in ("player_rest_days", "games_missed", "rest_days", "b2b", "opp_rest_days", "opp_b2b")]
NO_ABS = [c for c in X if not c.startswith("abs_")]
NO_VS = [c for c in X if not c.startswith("vs_")]


# Play style vs the defence (core.matchup): each player's role from his own recent numbers (big = top third in rebounds per minute,
# guard = top third in assists per minute, otherwise wing), and how tonight's opponent has done against that role beyond how it
# does against everyone (stat above or below the players' own norms, before the game). Tried per stat in the back-test and kept only
# where it lowered the error on the earlier season.
MATCHUP_STATS = ["pts", "reb", "ast", "tpm", "stl", "blk", "tov"]


def roles(p):
    fm = p.form_min.where(p.form_min > 0)
    ar, rr = p.form_ast / fm, p.form_reb / fm
    ok = p.form_min >= 15
    qa, qr = ar[ok].quantile(0.67), rr[ok].quantile(0.67)
    return pd.Series(np.where(rr >= qr, "big", np.where(ar >= qa, "guard", "wing")), index=p.index)


def add_matchup(p):
    from core.matchup import defence_vs_role
    played = p.played.astype(str).isin(["True", "1", "1.0"])
    p = p.copy()
    p["role"] = roles(p)
    by_role = defence_vs_role(p, MATCHUP_STATS, p.role, played, halflife=30, prior=30)
    overall = defence_vs_role(p, MATCHUP_STATS, pd.Series("all", index=p.index), played, halflife=30, prior=30)
    for s in MATCHUP_STATS:
        p[f"mu_{s}"] = by_role[f"dvr_{s}"] - overall[f"dvr_{s}"]
    return p


def matchup_cols(stat):
    return [f"mu_{s}" for s in (("pts", "reb", "ast") if stat == "pra" else PARTS.get(stat, (stat,)))]


def load():
    p = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    return add_matchup(p)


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
    """A regressor (gradient boosting, random forest, XGBoost, or the mean of all three) plus the columns it was
    trained on (columns with no data in the training rows are dropped, e.g. betting lines for 2024-25)."""

    def __init__(self, rows, stat, cols, method="hgb"):
        self.cols = [c for c in cols if rows[c].notna().any()]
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


def fit(rows, stat, cols=X, method="hgb"):
    return Fitted(rows, stat, cols, method)


def cols_for(stat, dists=None, use=None):
    """The feature list for a stat: X, plus the matchup columns where the back-test kept them."""
    if use is None:
        use = bool((dists or {}).get("_matchup", {}).get(stat, False))
    return X + matchup_cols(stat) if use else X


def oos(rows, stat, season, cols=X, method="hgb"):
    tr, te = rows[rows.season < season], rows[rows.season == season]
    mu = fit(tr, stat, cols, method).predict(te).clip(0)
    return te, mu


def backtest(p):
    rows = trainable(p)
    report, dists, methods, held, matchup = [], {}, {}, {}, {}
    for stat in STATS:
        # Matchup columns: kept for this stat only if they lower the error on the EARLIER season (paired t of at least 2)
        mc = matchup_cols(stat)
        c0, m0 = oos(rows, stat, CURRENT_SEASON - 1)
        _, m1 = oos(rows, stat, CURRENT_SEASON - 1, cols=X + mc)
        dm = np.abs(m0 - c0[stat].values) - np.abs(m1 - c0[stat].values)
        use_mu = bool(dm.mean() > 0 and dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) >= 2)
        matchup[stat] = use_mu
        cols = cols_for(stat, use=use_mu)
        e0, n0 = oos(rows, stat, CURRENT_SEASON)
        _, n1 = oos(rows, stat, CURRENT_SEASON, cols=X + mc)
        mu_gain = float(100 * (np.abs(n0 - e0[stat].values).mean() - np.abs(n1 - e0[stat].values).mean()) / np.abs(n0 - e0[stat].values).mean())
        # Four candidate learners; the winner is the lowest error on the EARLIER season (never on the evaluation season).
        cal, evs = {}, {}
        for meth in METHODS:
            cal_te, cal[meth] = oos(rows, stat, CURRENT_SEASON - 1, cols=cols, method=meth)
            ev, evs[meth] = oos(rows, stat, CURRENT_SEASON, cols=cols, method=meth)
        best = min(METHODS, key=lambda k: np.mean(np.abs(cal[k] - cal_te[stat].values)))
        cal_mu, ev_mu = cal[best], evs[best]
        mae = {k: float(np.mean(np.abs(evs[k] - ev[stat].values))) for k in METHODS}
        # Use the model for a stat only if it clearly beat the recent average on the EARLIER season.
        use_model = beats_average(cal_te, cal_mu, stat) >= 2
        ev_mu_model = ev_mu
        if not use_model:
            cal_mu = baseline(cal_te, stat).fillna(cal_te[stat].mean()).values
            ev_mu = baseline(ev, stat).fillna(ev[stat].mean()).values
        ev_nr = fit(rows[rows.season < CURRENT_SEASON], stat, NO_REST, best).predict(ev).clip(0)
        ev_na = fit(rows[rows.season < CURRENT_SEASON], stat, NO_ABS, best).predict(ev).clip(0)
        ev_nv = fit(rows[rows.season < CURRENT_SEASON], stat, NO_VS, "hgb").predict(ev).clip(0)  # same learner with/without
        vs_gain = float(100 * (np.abs(ev_nv - ev[stat].values).mean() - np.abs(evs["hgb"] - ev[stat].values).mean())
                        / np.abs(ev_nv - ev[stat].values).mean())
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
        report.append({"stat": STATS[stat], "source": "model" if use_model else "recent average", "method": best, **{f"mae_{k}": v for k, v in mae.items()}, "games": len(ev), "mae_model": float(np.mean(np.abs(ev_mu - y))),
                       "mae_recent_average": float(np.mean(absb)),
                       "gain_pct": float(100 * (np.mean(absb) - np.mean(np.abs(ev_mu - y))) / np.mean(absb)),
                       "t_vs_average": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))),
                       "rest_gain_pct": float(100 * (np.mean(np.abs(ev_nr - y)) - np.mean(np.abs(ev_mu_model - y))) / np.mean(np.abs(ev_nr - y))),
                       "opp_history_gain_pct": vs_gain, "matchup_used": use_mu, "matchup_gain_pct": mu_gain, "teammate_gain_pct": float(100 * (err_a.mean() - err_m.mean()) / err_a.mean()),
                       "teammate_t": float(d_a.mean() / (d_a.std(ddof=1) / np.sqrt(len(d_a)))),
                       "inside_80pct_range": float(np.mean((y >= lo) & (y <= hi))), "dist": disp.dist,
                       "confident_picks": probs["confident_picks"], "confident_hit_rate": probs["confident_hit_rate"]})
        dists[stat] = (disp, use_model)
        methods[stat] = best
        held[stat] = {"cal_ix": cal_te.index.values, "cal_mu": cal_mu, "ev_ix": ev.index.values, "ev_mu": ev_mu}
    dists["_methods"], dists["_held"], dists["_matchup"] = methods, held, matchup  # chosen learner per stat; held-out predictions for the simulation
    return pd.DataFrame(report), dists


def project(p, dists):
    """Projections (with 10th-90th percentile range) for every upcoming rotation player."""
    rows = trainable(p)
    fut = p[p.played == False].copy()  # noqa: E712
    out = fut[["game_id", "date", "player_id", "player", "team", "opp", "home", "role"] + [f"mu_{s}" for s in MATCHUP_STATS] + ["form_min", "last5_min", "starter_last",
               "player_rest_days", "games_missed", "rest_days", "b2b", "exp_margin", "total_line"]].copy()
    for stat in STATS:
        disp, use_model = dists[stat]
        mu = (fit(rows, stat, cols_for(stat, dists), method=dists['_methods'][stat]).predict(fut).clip(0) if use_model
              else baseline(fut, stat).fillna(rows[stat].mean()).values)
        center, scale = disp.params(mu)
        out[stat] = mu
        out[f"{stat}_center"], out[f"{stat}_scale"], out[f"{stat}_dist"] = center, scale, disp.dist
        out[f"{stat}_p10"] = quantile(disp.dist, center, scale, -1.2816)
        out[f"{stat}_p90"] = quantile(disp.dist, center, scale, 1.2816)
    return out


def apply_injuries(out, dists, injuries, effects):
    """Injury impact (core.injury): a player the report lists as Day-To-Day / Questionable / Doubtful has each stat's projection
    moved by the impact learned for that stat from graded lines (0 until it has enough listed games). The factor is kept in
    inj_factor_<stat> so the learner divides it back out."""
    from core import injury
    st = dict(zip(injuries.player_id.astype(str), injuries.status)) if len(injuries) and "status" in injuries else {}
    listed = out.player_id.astype(str).map(lambda pid: injury.is_listed(st.get(pid))).astype(bool)
    out["inj_listed"], out["inj_status"] = listed.values, out.player_id.astype(str).map(st).fillna("").values
    for stat in STATS:
        fac = np.where(listed, injury.factor(effects, stat, True), 1.0)
        out[f"inj_factor_{stat}"] = fac
        if (fac == 1.0).all():
            continue
        disp, _ = dists[stat]
        mu = out[stat].values * fac
        center, scale = disp.params(mu)
        out[stat], out[f"{stat}_center"], out[f"{stat}_scale"] = mu, center, scale
        out[f"{stat}_p10"] = quantile(disp.dist, center, scale, -1.2816)
        out[f"{stat}_p90"] = quantile(disp.dist, center, scale, 1.2816)
    return out
