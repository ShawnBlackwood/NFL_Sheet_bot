"""Bot 2 — Compiler.

Turns the raw downloads into clean, model-ready tables in data/processed/:

  games.csv          one row per game: scores, Vegas lines, weather, rest, Elo
  team_games.csv     one row per team per game, with point-in-time rolling form
  player_games.csv   one row per skill player per game (plus the upcoming game),
                     with rolling form, usage share, and opponent matchup context
  dvp.csv            defense-vs-position: what each defense has been allowing
  injuries.csv       the injury reports, newest first

Every rolling feature is computed only from games *before* the row's game, so the
same table is used both to train the models and to predict upcoming games.
"""
import numpy as np
import pandas as pd

from config import CURRENT_SEASON, PROCESSED, RAW, SEASONS, SKILL_POSITIONS

HALFLIFE = 4  # games; recent games count more than older ones
ELO_K, ELO_HOME, ELO_REVERT = 20.0, 48.0, 1 / 3


def ewm_prior(df: pd.DataFrame, by: str, cols: list[str], prefix: str) -> pd.DataFrame:
    """Exponentially weighted average of each column over prior rows only."""
    out = df.groupby(by, sort=False)[cols].transform(
        lambda s: s.shift(1).ewm(halflife=HALFLIFE, ignore_na=True).mean()
    )
    out.columns = [f"{prefix}{c}" for c in cols]
    return out


def read_seasons(name: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, low_memory=False) for s in SEASONS if (p := RAW / f"{name}_{s}.csv").exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- games + Elo
def build_games() -> pd.DataFrame:
    g = pd.read_csv(RAW / "schedules.csv", low_memory=False)
    g = g[g.season.isin(SEASONS)].copy()
    g["kickoff"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"), errors="coerce")
    g = g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    g["played"] = g.home_score.notna()
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["indoors"] = g.roof.isin(["dome", "closed"]).astype(int)
    g["home_implied"] = (g.total_line + g.spread_line) / 2
    g["away_implied"] = (g.total_line - g.spread_line) / 2

    # Elo ratings, updated game by game, regressed toward 1500 between seasons.
    elo, last_season = {}, None
    pre_h, pre_a = [], []
    for row in g.itertuples():
        if row.season != last_season:
            elo = {t: 1500 + (r - 1500) * (1 - ELO_REVERT) for t, r in elo.items()}
            last_season = row.season
        h, a = elo.get(row.home_team, 1500.0), elo.get(row.away_team, 1500.0)
        pre_h.append(h)
        pre_a.append(a)
        if not row.played:
            continue
        hfa = 0 if row.neutral else ELO_HOME
        exp_h = 1 / (1 + 10 ** (-(h + hfa - a) / 400))
        margin = row.home_score - row.away_score
        actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        mult = np.log(abs(margin) + 1) * 2.2 / ((abs(h + hfa - a) * 0.001) + 2.2) if margin else 1.0
        delta = ELO_K * mult * (actual - exp_h)
        elo[row.home_team], elo[row.away_team] = h + delta, a - delta
    g["home_elo"], g["away_elo"] = pre_h, pre_a
    g["elo_spread"] = (g.home_elo - g.away_elo + np.where(g.neutral == 1, 0, ELO_HOME)) / 25
    g.attrs["final_elo"] = elo
    return g


# ------------------------------------------------------------ team game rows
TEAM_FORM = ["points_for", "points_against", "off_epa_play", "def_epa_play", "off_yards", "def_yards",
             "off_pass_ypa", "def_pass_ypa", "off_rush_ypc", "def_rush_ypc", "turnovers", "takeaways",
             "sacks_made", "sacks_allowed", "pass_rate", "win"]


def build_team_games(games: pd.DataFrame) -> pd.DataFrame:
    cols = ["game_id", "season", "week", "game_type", "kickoff", "played", "neutral", "indoors",
            "div_game", "roof", "temp", "wind"]
    home = games[cols].assign(team=games.home_team, opp=games.away_team, is_home=1 - games.neutral,
                              points_for=games.home_score, points_against=games.away_score,
                              rest=games.home_rest, opp_rest=games.away_rest, elo=games.home_elo,
                              opp_elo=games.away_elo, vegas_spread=games.spread_line,
                              vegas_implied=games.home_implied)
    away = games[cols].assign(team=games.away_team, opp=games.home_team, is_home=0,
                              points_for=games.away_score, points_against=games.home_score,
                              rest=games.away_rest, opp_rest=games.home_rest, elo=games.away_elo,
                              opp_elo=games.home_elo, vegas_spread=-games.spread_line,
                              vegas_implied=games.away_implied)
    tg = pd.concat([home, away], ignore_index=True)
    tg["win"] = np.where(tg.played, (tg.points_for > tg.points_against) + 0.5 * (tg.points_for == tg.points_against), np.nan)

    ts = read_seasons("team_week")
    if not ts.empty:
        ts = ts.copy()
        ts["plays"] = ts.attempts + ts.sacks_suffered + ts.carries
        o = pd.DataFrame({
            "game_id": ts.game_id, "team": ts.team,
            "off_epa_play": (ts.passing_epa.fillna(0) + ts.rushing_epa.fillna(0)) / ts.plays,
            "off_yards": ts.passing_yards + ts.rushing_yards,
            "off_pass_ypa": ts.passing_yards / ts.attempts.replace(0, np.nan),
            "off_rush_ypc": ts.rushing_yards / ts.carries.replace(0, np.nan),
            "turnovers": ts.passing_interceptions + ts.fumbles_lost_total.fillna(0),
            "sacks_allowed": ts.sacks_suffered,
            "pass_rate": ts.attempts / (ts.attempts + ts.carries),
        })
        d = o.rename(columns={"team": "opp", "off_epa_play": "def_epa_play", "off_yards": "def_yards",
                              "off_pass_ypa": "def_pass_ypa", "off_rush_ypc": "def_rush_ypc",
                              "turnovers": "takeaways", "sacks_allowed": "sacks_made"}).drop(columns="pass_rate")
        tg = tg.merge(o, on=["game_id", "team"], how="left").merge(d, on=["game_id", "opp"], how="left")

    tg = tg.sort_values(["team", "kickoff"]).reset_index(drop=True)
    tg = pd.concat([tg, ewm_prior(tg, "team", TEAM_FORM, "form_")], axis=1)
    tg["season_games"] = tg.groupby(["team", "season"]).played.transform(lambda s: s.shift(1).fillna(False).cumsum())
    tg["season_win_pct"] = tg.groupby(["team", "season"]).win.transform(lambda s: s.shift(1).expanding().mean())
    return tg


# ----------------------------------------------------------- player game rows
PLAYER_STATS = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                "carries", "rushing_yards", "receptions", "targets", "receiving_yards", "total_tds",
                "fantasy_points_ppr", "target_share", "carry_share", "air_yards_share", "passing_epa",
                "rushing_epa", "receiving_epa"]


def build_player_games(games: pd.DataFrame, team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = read_seasons("player_week")
    p = p[p.season_type.isin(["REG", "POST"])].copy()
    p["position"] = p.position.replace({"FB": "RB"})
    p = p[p.position.isin(SKILL_POSITIONS)]
    p["total_tds"] = p.rushing_tds.fillna(0) + p.receiving_tds.fillna(0)
    team_carries = p.groupby(["game_id", "team"]).carries.transform("sum")
    p["carry_share"] = p.carries / team_carries.replace(0, np.nan)
    p["played"] = True

    # Defense vs position: production allowed by each defense to each position, per game.
    allowed = (p.groupby(["game_id", "opponent_team", "position"])
               [["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]]
               .sum().reset_index().rename(columns={"opponent_team": "defense"}))
    skel = team_games[["game_id", "team", "kickoff", "played"]].rename(columns={"team": "defense"})
    skel = skel.merge(pd.DataFrame({"position": SKILL_POSITIONS}), how="cross")
    dvp = skel.merge(allowed, on=["game_id", "defense", "position"], how="left")
    dvp.loc[dvp.played, ["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]] = (
        dvp.loc[dvp.played, ["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]].fillna(0))
    dvp = dvp.sort_values(["defense", "position", "kickoff"]).reset_index(drop=True)
    dvp["key"] = dvp.defense + "_" + dvp.position
    stat_cols = ["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]
    dvp = pd.concat([dvp, ewm_prior(dvp, "key", stat_cols, "dvp_")], axis=1)
    league = dvp.groupby(["game_id", "position"]).dvp_fantasy_points_ppr.transform("mean")
    dvp["dvp_fp_vs_avg"] = dvp.dvp_fantasy_points_ppr - league
    dvp = dvp.drop(columns="key")

    # Add a row for each active player's next scheduled game, so rolling features roll forward to it.
    upcoming = team_games[(~team_games.played) & (team_games.season == CURRENT_SEASON)]
    if not upcoming.empty:
        next_week = upcoming.week.min()
        nxt = upcoming[upcoming.week == next_week][["game_id", "team", "opp", "season", "week"]]
        cur = p[p.season == CURRENT_SEASON]
        recent_weeks = sorted(cur.week.unique())[-3:]
        last = (cur[cur.week.isin(recent_weeks)].sort_values("week")
                .groupby("player_id").tail(1)[["player_id", "player_display_name", "position", "team"]])
        future = last.merge(nxt, on="team").rename(columns={"opp": "opponent_team"})
        future["played"] = False
        future["season_type"] = "REG"
        p = pd.concat([p, future], ignore_index=True)

    p = p.merge(games[["game_id", "kickoff"]], on="game_id", how="left")
    p = p.sort_values(["player_id", "kickoff"]).reset_index(drop=True)
    p = pd.concat([p, ewm_prior(p, "player_id", PLAYER_STATS, "form_")], axis=1)
    p["last3_fp"] = p.groupby("player_id").fantasy_points_ppr.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    p["career_games"] = p.groupby("player_id").cumcount()
    p["season_games"] = p.groupby(["player_id", "season"]).cumcount()

    # Game context from the player's team, and opponent quality.
    ctx = team_games[["game_id", "team", "is_home", "vegas_spread", "vegas_implied", "indoors", "temp", "wind",
                      "form_points_for", "form_off_epa_play", "form_pass_rate"]]
    p = p.merge(ctx, on=["game_id", "team"], how="left")
    opp = team_games[["game_id", "team", "form_def_epa_play", "form_points_against", "form_def_pass_ypa",
                      "form_def_rush_ypc", "form_sacks_made"]].rename(columns={"team": "opponent_team"})
    opp.columns = ["game_id", "opponent_team"] + [f"opp_{c}" for c in opp.columns[2:]]
    p = p.merge(opp, on=["game_id", "opponent_team"], how="left")
    p = p.merge(dvp[["game_id", "defense", "position", "dvp_fantasy_points_ppr", "dvp_fp_vs_avg",
                     "dvp_passing_yards", "dvp_rushing_yards", "dvp_receiving_yards", "dvp_receptions"]]
                .rename(columns={"defense": "opponent_team"}), on=["game_id", "opponent_team", "position"], how="left")
    return p, dvp


def build_injuries() -> pd.DataFrame:
    inj = read_seasons("injuries")
    if inj.empty:
        return inj
    inj = inj[["season", "week", "team", "gsis_id", "full_name", "position", "report_status",
               "report_primary_injury", "practice_status"]]
    return inj.sort_values(["season", "week"], ascending=False)


def run():
    games = build_games()
    team_games = build_team_games(games)
    players, dvp = build_player_games(games, team_games)
    injuries = build_injuries()

    games.to_csv(PROCESSED / "games.csv", index=False)
    team_games.to_csv(PROCESSED / "team_games.csv", index=False)
    players.to_csv(PROCESSED / "player_games.csv", index=False)
    dvp.to_csv(PROCESSED / "dvp.csv", index=False)
    injuries.to_csv(PROCESSED / "injuries.csv", index=False)
    pd.Series(games.attrs["final_elo"]).rename("elo").to_csv(PROCESSED / "elo_current.csv", index_label="team")
    print(f"Compiler: {len(games)} games, {len(team_games)} team-games, "
          f"{len(players)} player-games, {len(injuries)} injury rows")


if __name__ == "__main__":
    run()
