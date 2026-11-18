"""Bot 3 — Predictor.

Trains models on the compiled history and predicts the upcoming week.

Team model   predicts each game's margin and total (→ scores, spread, win
             probability) from Elo, rolling offensive/defensive EPA, points,
             yardage efficiency, turnovers, sacks, rest, travel/home field,
             division games, roof and weather, and the Vegas lines.
Player model predicts each skill player's stat line from their rolling form and
             usage (target/carry/air-yard share), the opponent's defense vs
             their position, the team's implied points, game script (spread),
             home/away and weather, with a 10th–90th percentile range.

Accuracy is measured honestly: models are trained on seasons before the current
one, scored on the current season's completed games, then refit on everything.
"""
import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CURRENT_SEASON, OUTPUT, PROCESSED

GBM = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=25, l2_regularization=1.0, random_state=7)


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ===================================================================== teams
SIDE_FEATURES = ["elo", "form_points_for", "form_points_against", "form_off_epa_play", "form_def_epa_play",
                 "form_off_yards", "form_def_yards", "form_off_pass_ypa", "form_def_pass_ypa", "form_off_rush_ypc",
                 "form_def_rush_ypc", "form_turnovers", "form_takeaways", "form_sacks_made", "form_sacks_allowed",
                 "form_pass_rate", "form_win", "season_win_pct", "rest"]


def game_frame() -> pd.DataFrame:
    games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["kickoff"])
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    h = tg[SIDE_FEATURES + ["game_id", "team"]].add_prefix("h_").rename(columns={"h_game_id": "game_id", "h_team": "home_team"})
    a = tg[SIDE_FEATURES + ["game_id", "team"]].add_prefix("a_").rename(columns={"a_game_id": "game_id", "a_team": "away_team"})
    g = games.merge(h, on=["game_id", "home_team"]).merge(a, on=["game_id", "away_team"])
    # Fill missing lines (far-future games) with model-free estimates so every game can be scored.
    g["has_line"] = g.spread_line.notna().astype(int)
    g["spread_feat"] = g.spread_line.fillna(g.elo_spread)
    g["total_feat"] = g.total_line.fillna((g.h_form_points_for + g.a_form_points_for + g.h_form_points_against + g.a_form_points_against) / 2)
    for f in SIDE_FEATURES:
        g[f"d_{f}"] = g[f"h_{f}"] - g[f"a_{f}"]
    g["wind"] = g.wind.where(g.indoors == 0, 0)
    g["temp"] = g.temp.where(g.indoors == 0, 70)
    return g


TEAM_X = (["spread_feat", "total_feat", "elo_spread", "neutral", "indoors", "div_game", "wind", "temp", "has_line"]
          + [f"d_{f}" for f in SIDE_FEATURES] + [f"h_{f}" for f in SIDE_FEATURES] + [f"a_{f}" for f in SIDE_FEATURES])


def candidates():
    return {
        "ridge": lambda: make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
        "gbm": lambda: HistGradientBoostingRegressor(**GBM),
    }


def fit_team(g: pd.DataFrame):
    hist = g[g.played & (g.h_form_points_for.notna()) & (g.a_form_points_for.notna())]
    train, test = hist[hist.season < CURRENT_SEASON], hist[hist.season == CURRENT_SEASON]
    report, chosen = {}, {}
    for target in ["result", "total"]:
        best = None
        for name, make in candidates().items():
            m = make().fit(train[TEAM_X], train[target])
            mae = float(np.mean(np.abs(m.predict(test[TEAM_X]) - test[target]))) if len(test) else float("nan")
            if best is None or mae < best[1]:
                best = (name, mae, m)
        chosen[target] = best[0]
        vegas_col = "spread_line" if target == "result" else "total_line"
        report[target] = {"model": best[0], "holdout_mae": best[1],
                          "vegas_mae": float(np.nanmean(np.abs(test[vegas_col] - test[target]))) if len(test) else None}
        if target == "result" and len(test):
            pred = best[2].predict(test[TEAM_X])
            report["winner_accuracy"] = float(np.mean(np.sign(pred) == np.sign(test.result)))
            report["vegas_winner_accuracy"] = float(np.mean(np.sign(test.spread_line) == np.sign(test.result)))
            report["margin_sigma"] = float(np.std(pred - test.result))
            report["holdout_games"] = int(len(test))
    # Refit the chosen model types on all history for the live predictions.
    models = {t: candidates()[chosen[t]]().fit(hist[TEAM_X], hist[t]) for t in ["result", "total"]}
    sigma = report.get("margin_sigma") or float(np.std(models["result"].predict(hist[TEAM_X]) - hist.result))
    return models, max(sigma, 10.0), report


def predict_games(g, models, sigma):
    up = g[(~g.played) & (g.season == CURRENT_SEASON)].copy()
    up = up[up.week == up.week.min()]
    up["pred_margin"] = models["result"].predict(up[TEAM_X])
    up["pred_total"] = models["total"].predict(up[TEAM_X])
    up["pred_home_score"] = (up.pred_total + up.pred_margin) / 2
    up["pred_away_score"] = (up.pred_total - up.pred_margin) / 2
    up["home_win_prob"] = [norm_cdf(m / sigma) for m in up.pred_margin]
    return up


# =================================================================== players
PLAYER_X = (["form_" + c for c in ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                                    "carries", "rushing_yards", "receptions", "targets", "receiving_yards", "total_tds",
                                    "fantasy_points_ppr", "target_share", "carry_share", "air_yards_share",
                                    "passing_epa", "rushing_epa", "receiving_epa"]]
            + ["last3_fp", "career_games", "season_games", "is_home", "vegas_spread", "vegas_implied", "indoors",
               "temp", "wind", "form_points_for", "form_off_epa_play", "form_pass_rate", "opp_form_def_epa_play",
               "opp_form_points_against", "opp_form_def_pass_ypa", "opp_form_def_rush_ypc", "opp_form_sacks_made",
               "dvp_fantasy_points_ppr", "dvp_fp_vs_avg", "dvp_passing_yards", "dvp_rushing_yards",
               "dvp_receiving_yards", "dvp_receptions"])

PLAYER_TARGETS = {
    "QB": ["passing_yards", "passing_tds", "passing_interceptions", "completions", "rushing_yards", "fantasy_points_ppr"],
    "RB": ["carries", "rushing_yards", "receptions", "receiving_yards", "total_tds", "fantasy_points_ppr"],
    "WR": ["targets", "receptions", "receiving_yards", "total_tds", "fantasy_points_ppr"],
    "TE": ["targets", "receptions", "receiving_yards", "total_tds", "fantasy_points_ppr"],
}
GROUPS = {"QB": ["QB"], "RB": ["RB"], "WR/TE": ["WR", "TE"]}


def fit_predict_players(upcoming_games: pd.DataFrame):
    p = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    p = p.copy()
    p["is_te"] = (p.position == "TE").astype(int)
    X = PLAYER_X + ["is_te"]
    # Use the team model's implied points where Vegas has no line yet.
    implied = pd.concat([
        upcoming_games[["game_id", "home_team", "pred_home_score"]].set_axis(["game_id", "team", "model_implied"], axis=1),
        upcoming_games[["game_id", "away_team", "pred_away_score"]].set_axis(["game_id", "team", "model_implied"], axis=1)])
    p = p.merge(implied, on=["game_id", "team"], how="left")
    p["vegas_implied"] = p.vegas_implied.fillna(p.model_implied)

    hist = p[(p.played == True) & (p.career_games > 0)]  # noqa: E712
    future = p[p.played == False].copy()  # noqa: E712
    report, out = {}, []
    for group, positions in GROUPS.items():
        h = hist[hist.position.isin(positions)]
        f = future[future.position.isin(positions)].copy()
        stats = PLAYER_TARGETS[positions[0]]
        for stat in stats:
            rows = h[h[stat].notna()]
            train, test = rows[rows.season < CURRENT_SEASON], rows[rows.season == CURRENT_SEASON]
            if len(test):
                m = HistGradientBoostingRegressor(**GBM).fit(train[X], train[stat])
                report[f"{group} {stat}"] = {
                    "holdout_mae": float(np.mean(np.abs(m.predict(test[X]) - test[stat]))),
                    "baseline_mae": float(np.nanmean(np.abs(test[f"form_{stat}"].fillna(0) - test[stat]))),
                    "rows": int(len(test))}
            if f.empty:
                continue
            f[f"proj_{stat}"] = HistGradientBoostingRegressor(**GBM).fit(rows[X], rows[stat]).predict(f[X]).clip(0)
            if stat == "fantasy_points_ppr":
                for q in (0.1, 0.9):
                    qm = HistGradientBoostingRegressor(loss="quantile", quantile=q, **GBM).fit(rows[X], rows[stat])
                    f[f"proj_fp_p{int(q * 100)}"] = qm.predict(f[X])
        # Anytime TD (rushing or receiving): a classifier on "scored at least once".
        scored = (h.total_tds.fillna(0) >= 1).astype(int)
        train_mask = h.season < CURRENT_SEASON
        if (~train_mask).any():
            c = HistGradientBoostingClassifier(**GBM).fit(h.loc[train_mask, X], scored[train_mask])
            prob = c.predict_proba(h.loc[~train_mask, X])[:, 1]
            actual = scored[~train_mask]
            report[f"{group} anytime_td (Brier)"] = {
                "holdout_mae": float(np.mean((prob - actual) ** 2)),
                "baseline_mae": float(np.mean((actual.mean() - actual) ** 2)), "rows": int(len(actual))}
        if not f.empty:
            f["anytime_td_prob"] = HistGradientBoostingClassifier(**GBM).fit(h[X], scored).predict_proba(f[X])[:, 1]
        out.append(f)
    proj = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return proj, report, p


def run():
    g = game_frame()
    models, sigma, team_report = fit_team(g)
    games = predict_games(g, models, sigma)
    players, player_report, _ = fit_predict_players(games)
    games.to_csv(OUTPUT / "game_predictions.csv", index=False)
    players.to_csv(OUTPUT / "player_projections.csv", index=False)
    report = {"team": team_report, "players": player_report, "season": CURRENT_SEASON,
              "week": int(games.week.min()) if len(games) else None}
    (OUTPUT / "model_report.json").write_text(json.dumps(report, indent=2))
    print(f"Predictor: {len(games)} games and {len(players)} player projections for week {report['week']}")
    print(json.dumps(team_report, indent=2))
    return report


if __name__ == "__main__":
    run()
