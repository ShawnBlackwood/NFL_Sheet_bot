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
                "fantasy_points_ppr", "fantasy_pp", "rush_rec_yards", "pass_rush_yards", "target_share",
                "carry_share", "air_yards_share", "offense_pct", "passing_epa", "rushing_epa", "receiving_epa"]
DVP_STATS = ["fantasy_points_ppr", "passing_yards", "rushing_yards", "receiving_yards", "receptions"]


def add_snap_share(p: pd.DataFrame) -> pd.DataFrame:
    snaps = read_seasons("snap_counts")
    ids_path = RAW / "players.csv"
    if snaps.empty or not ids_path.exists():
        p["offense_pct"] = np.nan
        return p
    ids = pd.read_csv(ids_path, usecols=["gsis_id", "pfr_id"], low_memory=False).dropna().drop_duplicates("pfr_id")
    snaps = snaps.merge(ids, left_on="pfr_player_id", right_on="pfr_id")[["game_id", "gsis_id", "offense_pct"]]
    snaps = snaps.drop_duplicates(["game_id", "gsis_id"])
    return p.merge(snaps.rename(columns={"gsis_id": "player_id"}), on=["game_id", "player_id"], how="left")


def add_zero_stat_games(p: pd.DataFrame) -> pd.DataFrame:
    """Add a 0-stat row for skill players who took offensive snaps but recorded no stats.

    nflverse's weekly stats only list players who touched the ball, so a receiver who played
    20 snaps without a target is missing. PrizePicks and Polymarket grade that game as 0, so
    the bots must too (instead of voiding it), and the models should learn from it.
    Back-test (2025 and 2026 held out): 27 of 38 stat models more accurate, average projection
    bias from +0.63 to +0.08. Only games whose stats are already published get these rows."""
    snaps = read_seasons("snap_counts")
    ids_path = RAW / "players.csv"
    if snaps.empty or not ids_path.exists() or p.empty:
        return p
    ids = pd.read_csv(ids_path, usecols=["gsis_id", "pfr_id", "display_name", "position"], low_memory=False)
    ids = ids.dropna(subset=["gsis_id", "pfr_id"]).drop_duplicates("pfr_id")
    sn = snaps[snaps.offense_snaps.fillna(0) > 0].merge(ids, left_on="pfr_player_id", right_on="pfr_id",
                                                        suffixes=("_snap", ""))
    sn["position"] = sn.position.fillna(sn.position_snap).replace({"FB": "RB"})
    # Not QBs: a quarterback with snaps but no stats is almost always a backup taking a kneel-down,
    # and adding those made QB projections slightly worse in back-tests (RB/WR/TE got better).
    sn = sn[sn.position.isin(["RB", "WR", "TE"]) & sn.game_id.isin(set(p.game_id))]
    have = set(zip(p.game_id, p.player_id))
    sn = sn[[(g, i) not in have for g, i in zip(sn.game_id, sn.gsis_id)]].drop_duplicates(["game_id", "gsis_id"])
    if sn.empty:
        return p
    meta = p[["game_id", "season", "week", "season_type"]].drop_duplicates("game_id").set_index("game_id")
    zero = pd.DataFrame({"player_id": sn.gsis_id.values, "player_display_name": sn.display_name.values,
                         "player_name": sn.display_name.values, "position": sn.position.values,
                         "game_id": sn.game_id.values, "team": sn.team.values, "opponent_team": sn.opponent.values})
    for c in ("season", "week", "season_type"):
        zero[c] = zero.game_id.map(meta[c]).values
    stat_cols = [c for c in p.columns if c not in zero.columns and pd.api.types.is_numeric_dtype(p[c])]
    for c in stat_cols:
        zero[c] = 0.0
    return pd.concat([p, zero], ignore_index=True)


def roster_now() -> pd.DataFrame:
    """Each player's current roster status and team (nflverse players.csv, refreshed every run)."""
    path = RAW / "players.csv"
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "roster_status", "latest_team"])
    r = pd.read_csv(path, usecols=["gsis_id", "status", "latest_team"], low_memory=False).dropna(subset=["gsis_id"])
    return r.drop_duplicates("gsis_id").rename(columns={"gsis_id": "player_id", "status": "roster_status"})


# Only players on the active roster get an upcoming-game row: not injured reserve (RES), PUP,
# practice squad (DEV), cut, suspended, retired, etc. (none of them can play this week).
PLAYABLE_STATUS = {"ACT", "INA"}


def ruled_out(injuries: pd.DataFrame, week: int) -> set:
    """Players expected to miss the upcoming week.

    Uses this week's official report once it is out. Until then, players who were
    Out last week are assumed still out (multi-week injuries)."""
    cur = injuries[injuries.season == CURRENT_SEASON]
    now = cur[cur.week == week]
    out = set(now[now.report_status == "Out"].gsis_id)
    reported_teams = set(now.team)
    prev = cur[(cur.week == week - 1) & (cur.report_status == "Out") & (~cur.team.isin(reported_teams))]
    return out | set(prev.gsis_id)


def team_absences(p: pd.DataFrame, team_games: pd.DataFrame, out_ids: set) -> pd.DataFrame:
    """Usage left behind by teammates who are missing from a game.

    For each team-game: the recent target/carry/air-yard share of players who played in
    one of the team's previous two games but are absent from this one, and whether the
    previous starting QB is absent. For the upcoming game, "absent" = ruled out."""
    tg = team_games[["game_id", "team", "kickoff", "played"]].sort_values(["team", "kickoff"]).copy()
    tg["tgn"] = tg.groupby("team").cumcount()
    rows = p[p.played == True].merge(tg[["game_id", "team", "tgn"]], on=["game_id", "team"])  # noqa: E712
    rows = rows.sort_values(["player_id", "tgn"])
    for c in ["target_share", "carry_share", "air_yards_share"]:
        rows[f"r_{c}"] = rows.groupby("player_id")[c].transform(lambda s: s.fillna(0).rolling(3, min_periods=1).mean())
    rows["is_qb1"] = rows.attempts.fillna(0) == rows.groupby(["game_id", "team"]).attempts.transform("max")
    rows["is_qb1"] &= rows.attempts.fillna(0) >= 10

    # Each player's most recent appearance within the team's previous two games.
    keep = ["player_id", "team", "tgn", "r_target_share", "r_carry_share", "r_air_yards_share", "is_qb1"]
    cand = pd.concat([rows[keep].assign(orig=rows.tgn, tgn=rows.tgn + k) for k in (1, 2)])
    cand = cand.sort_values("orig", ascending=False).drop_duplicates(["player_id", "team", "tgn"])
    cand = cand.merge(tg[["team", "tgn", "game_id", "played"]], on=["team", "tgn"])
    present = set(zip(rows.game_id, rows.player_id))
    is_present = pd.Series([(g, pid) in present for g, pid in zip(cand.game_id, cand.player_id)], index=cand.index)
    gone = cand[(cand.played & ~is_present) | (~cand.played & cand.player_id.isin(out_ids))]

    out = (gone.groupby(["game_id", "team"])
           .agg(vacated_target_share=("r_target_share", "sum"), vacated_carry_share=("r_carry_share", "sum"),
                vacated_air_share=("r_air_yards_share", "sum")).reset_index())
    qb = gone[gone.is_qb1 & (gone.orig == gone.tgn - 1)][["game_id", "team"]].drop_duplicates().assign(qb_changed=1)
    out = tg[["game_id", "team"]].merge(out, on=["game_id", "team"], how="left").merge(qb, on=["game_id", "team"], how="left")
    out = out.fillna(0)
    for c in ["vacated_target_share", "vacated_carry_share", "vacated_air_share"]:
        out[c] = out[c].clip(0, 1)
    return out


def build_player_games(games: pd.DataFrame, team_games: pd.DataFrame, injuries: pd.DataFrame):
    p = read_seasons("player_week")
    p = p[p.season_type.isin(["REG", "POST"])].copy()
    p["position"] = p.position.replace({"FB": "RB"})
    p = p[p.position.isin(SKILL_POSITIONS)]
    p = add_zero_stat_games(p)
    z = lambda c: p[c].fillna(0)  # noqa: E731
    p["total_tds"] = z("rushing_tds") + z("receiving_tds")
    p["rush_rec_yards"] = z("rushing_yards") + z("receiving_yards")
    p["pass_rush_yards"] = z("passing_yards") + z("rushing_yards")
    # PrizePicks fantasy scoring.
    p["fantasy_pp"] = (0.04 * z("passing_yards") + 4 * z("passing_tds") - z("passing_interceptions")
                       + 0.1 * p.rush_rec_yards + 6 * p.total_tds + z("receptions")
                       + 2 * (z("passing_2pt_conversions") + z("rushing_2pt_conversions") + z("receiving_2pt_conversions"))
                       - z("fumbles_lost_total"))
    team_carries = p.groupby(["game_id", "team"]).carries.transform("sum")
    p["carry_share"] = p.carries / team_carries.replace(0, np.nan)
    p["played"] = True
    p = add_snap_share(p)

    # Defense vs position: production allowed by each defense to each position, per game.
    allowed = (p.groupby(["game_id", "opponent_team", "position"])[DVP_STATS]
               .sum().reset_index().rename(columns={"opponent_team": "defense"}))
    skel = team_games[["game_id", "team", "kickoff", "played"]].rename(columns={"team": "defense"})
    skel = skel.merge(pd.DataFrame({"position": SKILL_POSITIONS}), how="cross")
    dvp = skel.merge(allowed, on=["game_id", "defense", "position"], how="left")
    dvp.loc[dvp.played, DVP_STATS] = dvp.loc[dvp.played, DVP_STATS].fillna(0)
    dvp = dvp.sort_values(["defense", "position", "kickoff"]).reset_index(drop=True)
    dvp["key"] = dvp.defense + "_" + dvp.position
    dvp = pd.concat([dvp, ewm_prior(dvp, "key", DVP_STATS, "dvp_")], axis=1)
    league = dvp.groupby(["game_id", "position"]).dvp_fantasy_points_ppr.transform("mean")
    dvp["dvp_fp_vs_avg"] = dvp.dvp_fantasy_points_ppr - league
    dvp = dvp.drop(columns="key")

    # Add a row for each active player's next scheduled game, so rolling features roll forward to it.
    out_ids: set = set()
    upcoming = team_games[(~team_games.played) & (team_games.season == CURRENT_SEASON)]
    if not upcoming.empty:
        next_week = int(upcoming.week.min())
        out_ids = ruled_out(injuries, next_week) if not injuries.empty else set()
        nxt = upcoming[upcoming.week == next_week][["game_id", "team", "opp", "season", "week"]]
        cur = p[p.season == CURRENT_SEASON]
        recent_weeks = sorted(cur.week.unique())[-3:]
        last = (cur[cur.week.isin(recent_weeks)].sort_values("week")
                .groupby("player_id").tail(1)[["player_id", "player_display_name", "position", "team"]])
        # Current roster: drop players who can't play (IR, practice squad, cut...) and follow trades.
        roster = roster_now()
        last = last.merge(roster, on="player_id", how="left")
        last = last[last.roster_status.isna() | last.roster_status.isin(PLAYABLE_STATUS)]
        last["team"] = last.latest_team.where(last.latest_team.notna() & (last.latest_team != ""), last.team)
        last = last.drop(columns=["roster_status", "latest_team"])
        future = last.merge(nxt, on="team").rename(columns={"opp": "opponent_team"})
        future["played"] = False
        future["season_type"] = "REG"
        future["ruled_out"] = future.player_id.isin(out_ids)
        p = pd.concat([p, future], ignore_index=True)

    p = p.merge(games[["game_id", "kickoff"]], on="game_id", how="left")
    p = p.sort_values(["player_id", "kickoff"]).reset_index(drop=True)
    p = pd.concat([p, ewm_prior(p, "player_id", PLAYER_STATS, "form_")], axis=1)
    p["last3_fp"] = p.groupby("player_id").fantasy_pp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    p["career_games"] = p.groupby("player_id").cumcount()
    p["season_games"] = p.groupby(["player_id", "season"]).cumcount()
    p = add_player_rest(p, team_games)
    p = add_injury_features(p, injuries)

    # Game context from the player's team, teammates' absences, and opponent quality.
    ctx = team_games[["game_id", "team", "is_home", "vegas_spread", "vegas_implied", "indoors", "temp", "wind",
                      "form_points_for", "form_off_epa_play", "form_pass_rate"]]
    p = p.merge(ctx, on=["game_id", "team"], how="left")
    p = p.merge(team_absences(p, team_games, out_ids), on=["game_id", "team"], how="left")
    opp = team_games[["game_id", "team", "form_def_epa_play", "form_points_against", "form_def_pass_ypa",
                      "form_def_rush_ypc", "form_sacks_made"]].rename(columns={"team": "opponent_team"})
    opp.columns = ["game_id", "opponent_team"] + [f"opp_{c}" for c in opp.columns[2:]]
    p = p.merge(opp, on=["game_id", "opponent_team"], how="left")
    p = p.merge(dvp[["game_id", "defense", "position", "dvp_fantasy_points_ppr", "dvp_fp_vs_avg",
                     "dvp_passing_yards", "dvp_rushing_yards", "dvp_receiving_yards", "dvp_receptions"]]
                .rename(columns={"defense": "opponent_team"}), on=["game_id", "opponent_team", "position"], how="left")
    return p, dvp


MAX_REST_DAYS = 28  # longer gaps (offseason, long injuries) are treated alike


def add_player_rest(p: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Rest and availability for each player-game, from the player's own history (rows sorted by
    player and kickoff):
      player_rest_days    days since his previous game (capped; blank for a first game)
      player_games_missed his team's games since his previous one: a return from injury or benching
      team_rest_days      his team's days off before this game (short week, bye)
    The upcoming game's row uses the same history, so the features are known before kickoff."""
    prev = p.groupby("player_id").kickoff.shift(1)
    days = (pd.to_datetime(p.kickoff) - pd.to_datetime(prev)).dt.total_seconds() / 86400
    p["player_rest_days"] = days.clip(upper=MAX_REST_DAYS).round(1)
    order = team_games.sort_values(["team", "kickoff"]).assign(team_game_no=lambda t: t.groupby(["team", "season"]).cumcount())
    p = p.merge(order[["game_id", "team", "team_game_no", "rest"]].rename(columns={"rest": "team_rest_days"}),
                on=["game_id", "team"], how="left")
    same_season = p.groupby("player_id").season.shift(1) == p.season
    prev_no = p.groupby("player_id").team_game_no.shift(1)
    p["player_games_missed"] = np.where(same_season, (p.team_game_no - prev_no - 1).clip(lower=0), np.nan)
    return p.drop(columns="team_game_no")


INJ_PARTS = {"lower": ("Knee", "Ankle", "Hamstring", "Foot", "Calf", "Groin", "Hip", "Quad", "Toe", "Achilles", "Heel", "Shin", "Thigh"),
             "upper": ("Shoulder", "Hand", "Thumb", "Wrist", "Elbow", "Finger", "Pectoral", "Forearm", "Bicep", "Tricep", "Arm"),
             "head": ("Concussion", "Head"),
             "core": ("Back", "Rib", "Oblique", "Abdomen", "Chest", "Neck")}
INJ_FEATURES = ["inj_status", "inj_practice", "inj_lower", "inj_upper", "inj_head", "inj_core", "inj_weeks_listed"]


def add_injury_features(p: pd.DataFrame, injuries: pd.DataFrame) -> pd.DataFrame:
    """What the week's injury report says about each player-game (Dec 4, 2026; the user asked for an injury "impedance"):
      inj_status        0 not listed, 1 Questionable, 2 Doubtful (Out players do not play)
      inj_practice      0 full or no report, 1 limited, 2 did not practise (the last practice report of the week)
      inj_lower/upper/head/core  the body part listed (a foot or ankle hurts a runner more than a thumb does)
      inj_weeks_listed  of the 3 weeks before, how many he was on the report: an injury he has been playing through
    The model learns how much each matters per stat; nothing is set by hand."""
    for c in INJ_FEATURES:
        p[c] = 0.0
    if injuries is None or injuries.empty:
        return p
    inj = injuries.copy()
    inj = inj[inj.report_status.isin(["Questionable", "Doubtful", "Out"]) | inj.practice_status.fillna("").astype(str).str.contains("Limited|Did Not")]
    part = inj.report_primary_injury.fillna("").astype(str)
    rows = pd.DataFrame({"season": inj.season, "week": inj.week, "player_id": inj.gsis_id,
                         "inj_status": inj.report_status.map({"Questionable": 1.0, "Doubtful": 2.0}).fillna(0.0),
                         "inj_practice": np.where(inj.practice_status.fillna("").astype(str).str.startswith("Did Not"), 2.0,
                                                  np.where(inj.practice_status.fillna("").astype(str).str.startswith("Limited"), 1.0, 0.0))})
    for k, words in INJ_PARTS.items():
        rows[f"inj_{k}"] = part.str.contains("|".join(words), case=False, regex=True).fillna(False).astype(float).values
    rows = rows.sort_values(["inj_status", "inj_practice"]).drop_duplicates(["season", "week", "player_id"], keep="last")
    listed = set(zip(rows.season, rows.week, rows.player_id))
    p = p.drop(columns=INJ_FEATURES[:-1], errors="ignore").merge(rows, on=["season", "week", "player_id"], how="left")
    p[INJ_FEATURES[:-1]] = p[INJ_FEATURES[:-1]].fillna(0.0)
    p["inj_weeks_listed"] = [float(sum((s, w - k, pid) in listed for k in (1, 2, 3))) for s, w, pid in zip(p.season, p.week, p.player_id)]
    return p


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
    injuries = build_injuries()
    players, dvp = build_player_games(games, team_games, injuries)
    # A game's score is published within minutes, its player stats only overnight. Player props
    # and slips are graded only once the stats are in (otherwise every leg would look "did not play").
    games["stats_final"] = games.played & games.game_id.isin(set(players.loc[players.played == True, "game_id"]))  # noqa: E712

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
