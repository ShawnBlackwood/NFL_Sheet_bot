"""Bot 3 — Predictor.

Trains models on the compiled history and predicts the upcoming week, with
calibrated probabilities that can be compared directly to prop lines and
prediction-market prices.

Team model
  * Picks ridge vs gradient boosting per target (margin, total) by
    time-ordered cross-validation (each season predicted only from earlier ones).
  * Blends the model with the Vegas line using weights learned from the
    out-of-fold predictions (the market is very informative; the blend only
    trusts the model as much as it has earned).
  * Spread / total / team-total / win probabilities come from the blended
    estimate and the out-of-fold error spread (sigma).

Player model
  * One gradient-boosted model per position group and stat (PrizePicks-style
    markets: pass yds/TDs/attempts/completions/INT, rush yds/attempts,
    receptions, rec yds, targets, rush+rec yds, pass+rush yds, fantasy score).
  * Anytime-TD probability from a dedicated classifier.
  * Each stat gets an error distribution (normal with spread that grows with
    the projection, or Poisson for counts — whichever is better calibrated on
    held-out games), so P(over line) can be computed for any line.

All accuracy numbers are on games the models were not trained on.
"""
import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CURRENT_SEASON, OUTPUT, PROCESSED

GBM = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=25, l2_regularization=1.0, random_state=7)
SQRT2 = math.sqrt(2)


def norm_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / SQRT2))


def poisson_sf(k, mu):
    """P(X > k) for Poisson(mu), k integer >= 0 (vectorised)."""
    k, mu = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(mu, dtype=float))
    out = np.empty(k.shape)
    for i, (kk, m) in enumerate(zip(k.ravel(), mu.ravel())):
        m = max(m, 1e-9)
        cdf = sum(math.exp(-m) * m ** j / math.factorial(j) for j in range(int(kk) + 1))
        out.ravel()[i] = 1 - cdf
    return out


def no_vig(ml_home, ml_away):
    def imp(ml):
        return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))
    h, a = imp(ml_home), imp(ml_away)
    return h / (h + a)


# ===================================================================== teams
SIDE_FEATURES = ["elo", "form_points_for", "form_points_against", "form_off_epa_play", "form_def_epa_play",
                 "form_off_yards", "form_def_yards", "form_off_pass_ypa", "form_def_pass_ypa", "form_off_rush_ypc",
                 "form_def_rush_ypc", "form_turnovers", "form_takeaways", "form_sacks_made", "form_sacks_allowed",
                 "form_pass_rate", "form_win", "season_win_pct", "rest"]
TEAM_X = (["spread_feat", "total_feat", "elo_spread", "neutral", "indoors", "div_game", "wind", "temp", "has_line"]
          + [f"d_{f}" for f in SIDE_FEATURES] + [f"h_{f}" for f in SIDE_FEATURES] + [f"a_{f}" for f in SIDE_FEATURES])


def game_frame() -> pd.DataFrame:
    games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["kickoff"])
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    h = tg[SIDE_FEATURES + ["game_id", "team"]].add_prefix("h_").rename(columns={"h_game_id": "game_id", "h_team": "home_team"})
    a = tg[SIDE_FEATURES + ["game_id", "team"]].add_prefix("a_").rename(columns={"a_game_id": "game_id", "a_team": "away_team"})
    g = games.merge(h, on=["game_id", "home_team"]).merge(a, on=["game_id", "away_team"])
    g["has_line"] = g.spread_line.notna().astype(int)
    g["spread_feat"] = g.spread_line.fillna(g.elo_spread)
    g["total_feat"] = g.total_line.fillna((g.h_form_points_for + g.a_form_points_for + g.h_form_points_against + g.a_form_points_against) / 2)
    feats = {f"d_{f}": g[f"h_{f}"] - g[f"a_{f}"] for f in SIDE_FEATURES}
    g = pd.concat([g, pd.DataFrame(feats)], axis=1)
    g["wind"] = g.wind.where(g.indoors == 0, 0)
    g["temp"] = g.temp.where(g.indoors == 0, 70)
    g["vegas_home_prob"] = no_vig(g.home_moneyline, g.away_moneyline)
    return g


def candidates():
    return {
        "ridge": lambda: make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
        "gbm": lambda: HistGradientBoostingRegressor(**GBM),
    }


def forward_cv(hist, target, make):
    """Out-of-sample predictions in time order: each season is predicted by a model trained only on
    the seasons before it, so the first season gets none (NaN).

    Replaces leave-one-season-out, which let later seasons inform predictions of earlier ones.
    Back-tested on 2026 (weights learned from 2023-25 only): the model's weight fell from 0.04 to 0
    on margins and from 0.22 to 0.13 on totals, and 2026 margin error, total error and win-probability
    Brier all improved slightly; Vegas alone was still best, so the old scheme over-trusted the model."""
    pred = pd.Series(np.nan, index=hist.index)
    for s in sorted(hist.season.unique())[1:]:
        tr, te = hist.season < s, hist.season == s
        pred[te] = make().fit(hist.loc[tr, TEAM_X], hist.loc[tr, target]).predict(hist.loc[te, TEAM_X])
    return pred


def convex_weight(model, line, actual) -> float:
    """Weight w in [0, 1] for estimate = line + w * (model - line), by least squares.
    Never extrapolates beyond the market line."""
    diff = model - line
    denom = float(np.dot(diff, diff))
    return float(np.clip(np.dot(diff, actual - line) / denom, 0, 1)) if denom else 0.0


class Residuals:
    """Empirical outcome distribution around the estimate, from ~1,000 out-of-fold games.
    Keeps NFL quirks a bell curve misses (margins cluster at 3 and 7)."""

    def __init__(self, r):
        self.r = np.sort(np.asarray(r, float))

    def prob_over(self, mu, line):
        mu, line = np.broadcast_arrays(np.asarray(mu, float), np.asarray(line, float))
        # P(mu + r > line) = share of residuals above (line - mu); half-weight exact ties.
        thr = (line - mu).ravel()
        above = len(self.r) - np.searchsorted(self.r, thr, side="right")
        ties = np.searchsorted(self.r, thr, side="right") - np.searchsorted(self.r, thr, side="left")
        return ((above + 0.5 * ties) / len(self.r)).reshape(mu.shape)


def fit_team(g: pd.DataFrame, cutoff=None, save=True):
    """Fit the game models on every finished game (before `cutoff`, for walk-forward replays)."""
    hist = g[g.played & g.h_form_points_for.notna() & g.a_form_points_for.notna()].copy()
    if cutoff is not None:
        hist = hist[hist.kickoff < cutoff]
    report, models, weights = {}, {}, {}
    fit_rows = hist  # final models train on every finished game
    hist = hist[hist.season > hist.season.min()].copy()  # rows with time-ordered out-of-sample predictions
    for target, line in [("result", "spread_line"), ("total", "total_line")]:
        scores = {name: forward_cv(fit_rows, target, make).loc[hist.index] for name, make in candidates().items()}
        best = min(scores, key=lambda n: np.mean(np.abs(scores[n] - hist[target])))
        oof = scores[best]
        has = hist[line].notna()
        w = convex_weight(oof[has].values, hist.loc[has, line].values, hist.loc[has, target].values)
        blended = (hist[line] + w * (oof - hist[line])).where(has, oof)
        hist[f"oof_{target}"] = blended
        models[target] = candidates()[best]().fit(fit_rows[TEAM_X], fit_rows[target])
        weights[target] = w
        cur = hist.season == CURRENT_SEASON
        report[target] = {
            "model": best, "model_weight": round(w, 3),
            "cv_mae_model": float(np.mean(np.abs(oof - hist[target]))),
            "cv_mae_blend": float(np.mean(np.abs(blended - hist[target]))),
            "cv_mae_vegas": float(np.mean(np.abs(hist.loc[has, line] - hist.loc[has, target]))),
            "season_mae_blend": float(np.mean(np.abs(blended[cur] - hist.loc[cur, target]))),
            "season_mae_vegas": float(np.nanmean(np.abs(hist.loc[cur, line] - hist.loc[cur, target]))),
            "sigma": float(np.std(blended - hist[target])),
            "games": int(len(hist)),
        }
    hs = (hist.oof_total + hist.oof_result) / 2
    as_ = (hist.oof_total - hist.oof_result) / 2
    resid = {"margin": (hist.result - hist.oof_result).tolist(), "total": (hist.total - hist.oof_total).tolist(),
             "team": np.r_[hist.home_score - hs, hist.away_score - as_].tolist()}
    if save:
        (OUTPUT / "residuals.json").write_text(json.dumps(resid))
    p_home = Residuals(resid["margin"]).prob_over(hist.oof_result.values, 0)
    won = (hist.result > 0).astype(float).values
    ok = (hist.vegas_home_prob.notna() & (hist.result != 0)).values
    report["win_prob"] = {
        "brier_model": float(np.mean((p_home[ok] - won[ok]) ** 2)),
        "brier_vegas_novig": float(np.mean((hist.vegas_home_prob.values[ok] - won[ok]) ** 2)),
        "winner_accuracy": float(np.mean((p_home[ok] > 0.5) == (won[ok] == 1))),
        "vegas_winner_accuracy": float(np.mean((hist.vegas_home_prob.values[ok] > 0.5) == (won[ok] == 1))),
        "games": int(ok.sum()),
    }
    return models, weights, report, resid


def load_residuals():
    r = json.loads((OUTPUT / "residuals.json").read_text())
    return {k: Residuals(v) for k, v in r.items()}


def predict_games(g, models, weights, report, resid=None, rows=None):
    """Predict `rows` (default: the next unplayed week of the current season)."""
    if rows is None:
        up = g[(~g.played) & (g.season == CURRENT_SEASON)].copy()
        up = up[up.week == up.week.min()]
    else:
        up = rows.copy()
    for target, line in [("result", "spread_line"), ("total", "total_line")]:
        raw = models[target].predict(up[TEAM_X])
        up[f"model_{target}"] = raw
        up[f"pred_{target}"] = np.where(up[line].notna(), up[line] + weights[target] * (raw - up[line]), raw)
    up = up.rename(columns={"pred_result": "pred_margin"})
    up["pred_home_score"] = (up.pred_total + up.pred_margin) / 2
    up["pred_away_score"] = (up.pred_total - up.pred_margin) / 2
    margin_dist = Residuals(resid["margin"]) if resid is not None else load_residuals()["margin"]
    up["home_win_prob"] = margin_dist.prob_over(up.pred_margin.values, 0)
    return up


# =================================================================== players
PLAYER_X = (["form_" + c for c in ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                                    "carries", "rushing_yards", "receptions", "targets", "receiving_yards", "total_tds",
                                    "fantasy_points_ppr", "fantasy_pp", "target_share", "carry_share", "air_yards_share",
                                    "offense_pct", "passing_epa", "rushing_epa", "receiving_epa"]]
            + ["last3_fp", "career_games", "season_games", "is_home", "vegas_spread", "vegas_implied", "indoors",
               "temp", "wind", "form_points_for", "form_off_epa_play", "form_pass_rate", "opp_form_def_epa_play",
               "opp_form_points_against", "opp_form_def_pass_ypa", "opp_form_def_rush_ypc", "opp_form_sacks_made",
               "dvp_fantasy_points_ppr", "dvp_fp_vs_avg", "dvp_passing_yards", "dvp_rushing_yards",
               "dvp_receiving_yards", "dvp_receptions", "vacated_target_share", "vacated_carry_share",
               "vacated_air_share", "qb_changed", "is_te",
               # Rest and availability: days since his last game, team games he missed, team days off.
               # Back-tested on 2025-26: QB projections 3-7% more accurate, players returning from an
               # absence about 13% more accurate, no stat significantly worse.
               "player_rest_days", "player_games_missed", "team_rest_days"])

# Stat name in the data -> market label (PrizePicks / Polymarket wording).
STAT_LABELS = {
    "passing_yards": "Pass Yards", "passing_tds": "Pass TDs", "attempts": "Pass Attempts",
    "completions": "Pass Completions", "passing_interceptions": "Interceptions", "pass_rush_yards": "Pass+Rush Yds",
    "rushing_yards": "Rush Yards", "carries": "Rush Attempts", "receptions": "Receptions",
    "receiving_yards": "Receiving Yards", "targets": "Targets", "rush_rec_yards": "Rush+Rec Yds",
    "total_tds": "Rush+Rec TDs", "fantasy_pp": "Fantasy Score",
}
COUNT_STATS = {"passing_tds", "attempts", "completions", "passing_interceptions", "carries", "receptions",
               "targets", "total_tds"}
PLAYER_TARGETS = {
    "QB": ["passing_yards", "passing_tds", "attempts", "completions", "passing_interceptions", "rushing_yards",
           "pass_rush_yards", "fantasy_pp"],
    "RB": ["rushing_yards", "carries", "receptions", "receiving_yards", "rush_rec_yards", "fantasy_pp"],
    "WR": ["receptions", "receiving_yards", "targets", "rush_rec_yards", "fantasy_pp"],
}
GROUPS = {"QB": ["QB"], "RB": ["RB"], "WR/TE": ["WR", "TE"]}


def over_prob(dist, center, scale, line):
    """P(stat > line) under the stat's fitted distribution (same formulas the spreadsheet uses)."""
    line = np.asarray(line, dtype=float)
    if dist == "poisson":
        return poisson_sf(np.floor(line), center)
    if dist == "sqrtnormal":
        return 1 - norm_cdf((np.sqrt(np.maximum(line, 0)) - center) / scale)
    return 1 - norm_cdf((line - center) / scale)


class Dispersion:
    """Maps a projected mean to a full outcome distribution.

    normal      center = mean, spread grows linearly with the mean
    sqrtnormal  normal on the square-root scale: captures the right skew of yardage
                (players land under their average more often than over)
    poisson     for low counts such as TDs and receptions
    """

    def __init__(self, dist):
        self.dist = dist

    def fit(self, mu, y):
        mu, y = np.asarray(mu, float).clip(0), np.asarray(y, float).clip(0)
        if self.dist == "sqrtnormal":
            x, t = np.sqrt(mu), np.sqrt(y)
        else:
            x, t = mu, y
        lr = LinearRegression().fit(x.reshape(-1, 1), t)
        self.a, self.b = (float(lr.intercept_), float(lr.coef_[0])) if self.dist != "poisson" else (0.0, 1.0)
        absr = np.abs(t - (self.a + self.b * x)) * math.sqrt(math.pi / 2)
        sl = LinearRegression().fit(x.reshape(-1, 1), absr)
        self.c, self.d = float(sl.intercept_), float(sl.coef_[0])
        self.floor = max(float(np.percentile(absr, 10)), 0.05 if self.dist == "sqrtnormal" else 0.3)
        return self

    def params(self, mu):
        mu = np.asarray(mu, float).clip(0)
        x = np.sqrt(mu) if self.dist == "sqrtnormal" else mu
        center = np.maximum(self.a + self.b * x, 0)
        return center, np.maximum(self.c + self.d * x, self.floor)

    def prob_over(self, mu, line):
        center, scale = self.params(mu)
        return over_prob(self.dist, center, scale, line)


def proxy_line(form):
    """Stand-in for a sportsbook line in back-tests: recent average rounded down to .5."""
    return np.floor(np.nan_to_num(np.asarray(form, float), nan=0)) + 0.5


def score_probs(p, hit):
    p = np.asarray(p, float)
    conf = np.maximum(p, 1 - p) >= 0.58
    return {"brier": float(np.mean((p - hit) ** 2)), "brier_coinflip": float(np.mean((0.5 - hit) ** 2)),
            "confident_picks": int(conf.sum()),
            "confident_hit_rate": float(np.mean((p[conf] > 0.5) == (hit[conf] == 1))) if conf.any() else None}


def choose_dispersion(stat, cal, ev):
    """Pick the outcome distribution for a stat.

    Each candidate is fitted on the previous season's out-of-sample predictions (cal) and
    scored by log loss on the current season (ev). The chosen distribution keeps the
    previous-season fit as its fixed baseline; drift during the current season is learned
    separately, from graded live predictions (see bot_learner.calibration)."""
    names = ["normal", "sqrtnormal"] + (["poisson"] if stat in COUNT_STATS else [])
    line = proxy_line(ev.form)
    hit = (ev.y.values > line).astype(float)
    best = None
    for n in names:
        p = np.clip(Dispersion(n).fit(cal.mu, cal.y).prob_over(ev.mu, line), 0.02, 0.98)
        ll = float(-np.mean(hit * np.log(p) + (1 - hit) * np.log(1 - p)))
        if best is None or ll < best[1]:
            best = (n, ll, p)
    return Dispersion(best[0]).fit(cal.mu, cal.y), {"dist": best[0], **score_probs(best[2], hit)}


def sample_weights(rows, decay):
    """Recency weighting: each season back counts `decay` times as much."""
    return np.power(decay, (CURRENT_SEASON - rows.season.values).clip(0))


def fit_gbm(rows, target, cfg, classifier=False):
    """Fit a gradient-boosted model with the given settings.

    Recency weighting is applied by keeping each older-season row with probability
    decay^(seasons back), with a fixed seed. That has the same expected effect as sample
    weights, which make scikit-learn's histogram boosting about 25x slower."""
    cls = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
    decay = cfg.get("decay", 1.0)
    if decay < 1:
        keep = np.random.default_rng(7).random(len(rows)) < sample_weights(rows, decay)
        rows = rows[keep]
    params = {**GBM, **cfg.get("params", {})}
    y = rows[target]
    if classifier:
        params.pop("loss", None)  # classifiers always use log loss
    elif params.get("loss") == "poisson":
        y = y.clip(lower=0)  # Poisson loss needs y >= 0 (a few rushing totals are negative)
    return cls(**params).fit(rows[PLAYER_X], y)


def td_probability(train_rows, predict_rows):
    """P(at least one rushing/receiving TD): the average of every candidate model setting.

    Touchdowns are rare (about 14% of QB games), so single models swing a lot from one
    setting to another for individual players. Averaging the candidates is steadier and
    scored as well as the best single setting on held-out games."""
    import bot_learner as learner
    rows = train_rows.assign(_y=(train_rows.total_tds.fillna(0) >= 1).astype(int))
    # Settings that only change the regression loss would repeat another setting as a classifier.
    cfgs = [c for c in learner.CANDIDATES if "loss" not in c.get("params", {})]
    return np.mean([fit_gbm(rows, "_y", cfg, classifier=True).predict_proba(predict_rows[PLAYER_X])[:, 1]
                    for cfg in cfgs], axis=0)


def player_frame(upcoming_games=None):
    """Compiled player-game rows with the team-implied points each game was expected to score."""
    p = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    p = p.copy().assign(is_te=(p.position == "TE").astype(int))
    if upcoming_games is not None and len(upcoming_games):
        implied = pd.concat([
            upcoming_games[["game_id", "home_team", "pred_home_score"]].set_axis(["game_id", "team", "model_implied"], axis=1),
            upcoming_games[["game_id", "away_team", "pred_away_score"]].set_axis(["game_id", "team", "model_implied"], axis=1)])
        p = p.merge(implied, on=["game_id", "team"], how="left")
        p["vegas_implied"] = p.vegas_implied.fillna(p.model_implied)
    p["kickoff"] = pd.to_datetime(p.kickoff)
    return p


def oos_predictions(rows, stat, season, cfg):
    tr, te = rows[rows.season < season], rows[rows.season == season]
    mu = fit_gbm(tr, stat, cfg).predict(te[PLAYER_X]).clip(0)
    return pd.DataFrame({"mu": mu, "y": te[stat].values, "form": te[f"form_{stat}"].values})


def base_dispersions(hist, learner):
    """Baseline outcome distribution for every (group, stat), plus held-out scores."""
    out, report = {}, {}
    for group, positions in GROUPS.items():
        h = hist[hist.position.isin(positions)]
        for stat in PLAYER_TARGETS[positions[0]]:
            rows = h[h[stat].notna()]
            cfg = learner.champion(f"{group}|{stat}")
            cal, ev = oos_predictions(rows, stat, CURRENT_SEASON - 1, cfg), oos_predictions(rows, stat, CURRENT_SEASON, cfg)
            disp, probs = choose_dispersion(stat, cal, ev)
            out[(group, stat)] = disp
            report[f"{group} {STAT_LABELS[stat]}"] = {
                "holdout_mae": float(np.mean(np.abs(ev.mu - ev.y))),
                "baseline_mae": float(np.mean(np.abs(np.nan_to_num(ev.form) - ev.y))),
                "rows": int(len(ev)), "model": cfg.get("name", "default"), **probs}
    return out, report


def dist_rows(f, label, mu, base, final, td=False):
    bc, bs = (mu, np.sqrt(mu)) if td else base.params(mu)
    c, sc = (final.params(mu) if not td else (mu * final.b, np.sqrt(mu * final.b)))
    med = c ** 2 if final.dist == "sqrtnormal" else (np.floor(c) if td else c)
    return pd.DataFrame({
        "game_id": f.game_id.values, "season": f.season.values, "week": f.week.values,
        "player_id": f.player_id.values, "player": f.player_display_name.values, "team": f.team.values,
        "opp": f.opponent_team.values, "position": f.position.values, "stat": label, "projection": mu,
        "median": np.clip(med, 0, None), "center": c, "scale": sc, "dist": final.dist,
        "base_center": bc, "base_scale": bs})


def td_dispersion():
    d = Dispersion("poisson")
    d.a, d.b, d.c, d.d, d.floor = 0.0, 1.0, 0.0, 1.0, 0.0
    return d


def fit_predict_players(upcoming_games: pd.DataFrame):
    import bot_learner as learner

    p = player_frame(upcoming_games)
    hist = p[(p.played == True) & (p.career_games > 0)]  # noqa: E712
    future = p[(p.played == False) & (p.ruled_out != True)].copy()  # noqa: E712
    bases, report = base_dispersions(hist, learner)
    out, dists, stat_models = [], [], []
    for group, positions in GROUPS.items():
        h = hist[hist.position.isin(positions)]
        f = future[future.position.isin(positions)].copy()
        for stat in PLAYER_TARGETS[positions[0]]:
            rows = h[h[stat].notna()]
            label = STAT_LABELS[stat]
            base = bases[(group, stat)]
            final = learner.calibrated(group, label, base)  # baseline + correction learned from live results
            stat_models.append({"group": group, "stat": label, "dist": final.dist, "a": final.a, "b": final.b,
                                "c": final.c, "d": final.d, "floor": final.floor})
            if f.empty:
                continue
            mu = fit_gbm(rows, stat, learner.champion(f"{group}|{stat}")).predict(f[PLAYER_X]).clip(0)
            f[f"proj_{stat}"] = mu
            dists.append(dist_rows(f, label, mu, base, final))

        # Anytime TD (rushing or receiving): classifier on "scored at least once".
        scored = (h.total_tds.fillna(0) >= 1).astype(int)
        tr = h.season < CURRENT_SEASON
        prob = td_probability(h[tr], h[~tr])
        actual = scored[~tr].values
        report[f"{group} Anytime TD"] = {"holdout_mae": None, "baseline_mae": None, "rows": int(len(actual)),
                                         "dist": "classifier", **score_probs(prob, actual),
                                         "brier_coinflip": float(np.mean((actual.mean() - actual) ** 2))}
        td_final = learner.calibrated(group, STAT_LABELS["total_tds"], td_dispersion())
        stat_models.append({"group": group, "stat": STAT_LABELS["total_tds"], "dist": "poisson",
                            "a": 0.0, "b": td_final.b, "c": 0.0, "d": 1.0, "floor": 0.0})
        if not f.empty:
            raw = td_probability(h, f)
            mu_td = -np.log(1 - np.clip(raw, 0, 0.99))  # Poisson mean consistent with P(TD >= 1)
            f["proj_total_tds"] = mu_td
            f["anytime_td_prob"] = 1 - np.exp(-mu_td * td_final.b)  # after live calibration
            dists.append(dist_rows(f, STAT_LABELS["total_tds"], mu_td, None, td_final, td=True))
        out.append(f)
    proj = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    dist_table = pd.concat(dists, ignore_index=True) if dists else pd.DataFrame()
    pd.DataFrame(stat_models).to_csv(OUTPUT / "stat_models.csv", index=False)
    return proj, dist_table, report


def run():
    import markets

    g = game_frame()
    models, weights, team_report, _ = fit_team(g)
    games = predict_games(g, models, weights, team_report)
    players, dists, player_report = fit_predict_players(games)
    games.to_csv(OUTPUT / "game_predictions.csv", index=False)
    players.to_csv(OUTPUT / "player_projections.csv", index=False)
    dists.to_csv(OUTPUT / "prop_distributions.csv", index=False)
    edges = markets.polymarket_edges(games, dists)
    edges.to_csv(OUTPUT / "polymarket_edges.csv", index=False)
    report = {"team": team_report, "players": player_report, "season": CURRENT_SEASON,
              "week": int(games.week.min()) if len(games) else None}
    (OUTPUT / "model_report.json").write_text(json.dumps(report, indent=2))
    print(f"Predictor: {len(games)} games, {len(players)} players, {len(dists)} prop distributions, "
          f"{len(edges)} Polymarket comparisons for week {report['week']}")
    print(json.dumps(team_report, indent=2))
    return report


if __name__ == "__main__":
    run()
