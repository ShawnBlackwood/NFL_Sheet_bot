"""NFL Sink or Swim Players: who is likely to finish below his last-6-game average this week (passing, rushing and receiving yards,
receptions), judged on the matchup and the game around him. See core/fade.py for the method; six games is about a third of a season,
long enough to be a real average and short enough to follow a changing role."""
import json

import numpy as np
import pandas as pd

from config import MEMORY, PROCESSED
from core import fade
from core.tz import et_naive_to_ct

WINDOW = 6
STATS = {"passing_yards": "Pass Yards", "rushing_yards": "Rush Yards", "receiving_yards": "Receiving Yards", "receptions": "Receptions"}
POS = {"passing_yards": ["QB"], "rushing_yards": ["RB", "QB"], "receiving_yards": ["WR", "TE", "RB"], "receptions": ["WR", "TE", "RB"]}
MIN_LEVEL = {"passing_yards": 150, "rushing_yards": 30, "receiving_yards": 30, "receptions": 2.5}  # only players books post props for
FEATS = ["hot", "opp_d", "low_total", "script", "road", "snap_trend", "weather", "returning", "qb_change"]
# opp_d: the defence gives up less than the league; low_total: fewer points expected for his team than it usually scores;
# script: a big favourite runs more and passes less (sign depends on the stat, so it is learned, not forced)
EXPECT = {"hot": 1, "opp_d": 1, "low_total": 1, "road": 1, "snap_trend": -1, "weather": 1, "returning": 1, "qb_change": 1}


def frame(stat):
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False)
    pg = pg[pg.season_type == "REG"].copy()
    pg["played"] = pg.played.astype(str).eq("True")
    pg = pg[pg.position.isin(POS[stat])].sort_values(["player_id", "season", "week"])
    on = pg.played & pg[stat].notna()
    roll = pg.assign(v=pg[stat].where(on))[on].groupby(["player_id", "season"]).v.transform(
        lambda s: s.rolling(WINDOW, min_periods=WINDOW).mean())
    pg["recent_after"] = roll
    pg["recent"] = pg.groupby(["player_id", "season"]).recent_after.transform(lambda s: s.ffill().shift(1))
    l5 = pg.assign(v=pg[stat].where(on))[on].groupby(["player_id", "season"]).v.transform(lambda s: s.rolling(3, min_periods=3).mean())
    pg["last5"] = pd.Series(l5, index=pg.index).groupby([pg.player_id, pg.season]).transform(lambda s: s.ffill().shift(1))  # last 3 games
    pg["form"] = pg[f"form_{stat}"]
    pg["hot"] = (pg.recent - pg.form) / pg.form.abs().clip(lower=1)
    # opponent: what this defence allows at the player's position vs the league that season
    dvp = pg[f"dvp_{stat}"] if f"dvp_{stat}" in pg else pg.dvp_fantasy_points_ppr
    lg = dvp.groupby([pg.season, pg.position]).transform("mean")
    pg["opp_d"] = -(dvp - lg) / lg.abs().clip(lower=1)
    pg["low_total"] = -(pg.vegas_implied - pg.form_points_for)
    pg["script"] = -pg.vegas_spread.fillna(0)  # positive: his team is favoured (spread from his team's side, negative = favourite)
    pg["road"] = 1 - pg.is_home.astype(float)
    pg["snap_trend"] = (pg.groupby("player_id").offense_pct.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
                        - pg.form_offense_pct).fillna(0)
    pg["weather"] = ((pg.wind.fillna(0) >= 15) | (pg.temp.fillna(60) <= 25)).astype(float) * (1 - pg.indoors.fillna(0).astype(float))
    pg["returning"] = (pg.player_games_missed.fillna(0) > 0).astype(float)
    pg["qb_change"] = pg.qb_changed.fillna(0).astype(float) if "qb_changed" in pg else 0.0
    pg["under"] = np.where(on & pg.recent.notna(), (pg[stat] < pg.recent).astype(float), np.nan)
    pg["stat"] = stat
    gm = pd.read_csv(PROCESSED / "games.csv", usecols=["game_id", "played"])
    pg["upcoming"] = ~pg.game_id.isin(gm[gm.played.astype(str) == "True"].game_id)  # a past game he sat out is not upcoming
    pg["player"], pg["opp"], pg["date"] = pg.player_display_name, pg.opponent_team, pg.kickoff.astype(str).str[:10]
    keep = (pg.recent >= MIN_LEVEL[stat]) & (pg.form_offense_pct.fillna(0) >= 0.4)
    # upcoming games: only players not ruled out
    keep &= pg.played | (pg.ruled_out.astype(str) != "True")
    return pg[keep & pg.recent.notna()]


def _t(fmt, cond):
    return lambda r: fmt(r) if cond(r) else ""


TEXT = {
    "hot": _t(lambda r: f"Hot stretch: last {WINDOW} avg {r.recent:.1f} vs season {r.form:.1f}, due to cool", lambda r: r.recent > 1.1 * r.form),
    "opp_d": _t(lambda r: f"Defence: {r.opp} allows less than the league at his position", lambda r: r.opp_d > 0.1),
    "low_total": _t(lambda r: f"Low total: {r.team} expected {r.vegas_implied:.1f} pts vs its usual {r.form_points_for:.1f}", lambda r: r.low_total > 2),
    "script": _t(lambda r: f"Game script: spread {r.vegas_spread:+.1f}", lambda r: abs(r.vegas_spread) >= 7),
    "road": _t(lambda r: "Road game", lambda r: r.road == 1),
    "snap_trend": _t(lambda r: "Snap share falling over the last 3 games", lambda r: r.snap_trend < -0.05),
    "weather": _t(lambda r: f"Weather: wind {r.wind:.0f} mph, {r.temp:.0f}°F", lambda r: r.weather == 1),
    "returning": _t(lambda r: "Returning from a missed game", lambda r: r.returning == 1),
    "qb_change": _t(lambda r: "Different quarterback this week", lambda r: r.qb_change == 1),
}


def build(stamp):
    checks, ups, done = {}, [], {}
    for stat in STATS:
        d = frame(stat)
        m, mu, sd, kept, check, usual = fade.fit_stat(d[d.under.notna()], FEATS, EXPECT, min_train=1500)
        checks[stat] = check
        up = fade.flag(d[~d.played & d.upcoming], m, mu, sd, kept, usual, TEXT)
        if len(up):
            up["tip"] = et_naive_to_ct(up.kickoff.astype(str)).values
            ups.append(up)
        fin = d[d.played]
        done.update({(str(r.game_id), r.player, stat): float(getattr(r, stat)) for r in fin.itertuples(index=False)})
    up = pd.concat(ups, ignore_index=True) if ups else pd.DataFrame()
    (MEMORY / "fade_model.json").write_text(json.dumps(checks))
    record = fade.log_and_grade(MEMORY / "fade_log.csv.gz", "NFL", up, done, stamp)
    t = fade.tab_rows(up, checks, "NFL", WINDOW, STATS, record)
    return t.rename(columns={"Last 5 avg": "Last 3 avg"})
