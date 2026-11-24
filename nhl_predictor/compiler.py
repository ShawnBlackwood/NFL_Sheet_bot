"""Compiler: cached box scores -> model-ready tables (point-in-time features only).

player_games.csv   one row per player per finished game, plus one row per likely player for each upcoming game
team_games.csv     one row per team per game with rolling goals / shots form and rest

Every rolling feature uses only games BEFORE the row's game, so the same table trains the models and projects
upcoming games. (The league publishes no injury feed, so upcoming lineups are the players who played recently.)"""
import gzip
import json

import numpy as np
import pandas as pd

from config import MIN_TOI, PROCESSED, RAW

HP, HT = 8, 10  # EWM half-lives (games) for players and teams
FORM = ["toi", "sog", "goals", "ast", "pts", "hits", "blk", "saves", "shots_against"]


def ewm_prior(df, by, cols, prefix, halflife):
    out = df.groupby(by, sort=False)[cols].transform(lambda s: s.shift(1).ewm(halflife=halflife, ignore_na=True).mean())
    out.columns = [f"{prefix}{c}" for c in cols]
    return out


def load():
    games = json.load(gzip.open(RAW / "games.json.gz", "rt"))
    up = json.loads((RAW / "upcoming.json").read_text())
    return games, up


def build():
    games, upcoming = load()
    trows, prows = [], []
    for g in games.values():
        ab = list(g["teams"])
        if len(ab) != 2 or any(g["teams"][t]["score"] is None for t in ab):
            continue
        sog = {t: sum(p.get("sog", 0) or 0 for p in g["players"] if p["team"] == t) for t in ab}
        for t in ab:
            o = ab[1] if t == ab[0] else ab[0]
            trows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "team": t, "opp": o,
                          "home": int(g["teams"][t]["home"]), "gf": g["teams"][t]["score"], "ga": g["teams"][o]["score"],
                          "sf": sog[t], "sa": sog[o], "ot": int(g.get("last_period", "REG") != "REG"), "played": True})
        for p in g["players"]:
            o = ab[1] if p["team"] == ab[0] else ab[0]
            prows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "opp": o,
                          "home": int(g["teams"][p["team"]]["home"]), "played": True, **p})
    for g in upcoming:
        for t, v in g["teams"].items():
            o = next(k for k in g["teams"] if k != t)
            trows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "team": t, "opp": o,
                          "home": int(v["home"]), "gf": np.nan, "ga": np.nan, "sf": np.nan, "sa": np.nan, "ot": np.nan,
                          "played": False})
    tg = pd.DataFrame(trows).sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    pg = pd.DataFrame(prows)
    for c in ("saves", "shots_against", "goals_against"):
        if c not in pg:
            pg[c] = np.nan

    # ---- team features
    tg["date_dt"] = pd.to_datetime(tg.date)
    tg["rest_days"] = tg.groupby("team").date_dt.diff().dt.days.clip(upper=7)
    tg["b2b"] = (tg.rest_days == 1).astype(float).where(tg.rest_days.notna())
    tg["team_game_no"] = tg.groupby(["team", "season"]).cumcount()
    tg = pd.concat([tg, ewm_prior(tg, "team", ["gf", "ga", "sf", "sa"], "form_", HT)], axis=1)
    opp = tg[["game_id", "team", "form_gf", "form_ga", "form_sf", "form_sa", "rest_days", "b2b"]].rename(
        columns={"team": "opp", "form_gf": "opp_form_gf", "form_ga": "opp_form_ga", "form_sf": "opp_form_sf",
                 "form_sa": "opp_form_sa", "rest_days": "opp_rest_days", "b2b": "opp_b2b"})
    tg = tg.merge(opp, on=["game_id", "opp"], how="left")

    # ---- likely players for upcoming games: skaters with real ice time lately, and each team's last starting goalie
    if len(pg):
        pg = pg.sort_values(["date", "game_id"])
        recent = pg.groupby("player_id").tail(5)
        cur = recent.groupby(["player_id", "name", "pos"]).agg(team=("team", "last"), m=("toi", "mean"), n=("toi", "size"),
                                                               last=("date", "max")).reset_index()
        cur = cur[pd.to_datetime(cur["last"]) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=21)]
        sk = cur[(cur.pos != "G") & (cur.m >= MIN_TOI - 1) & (cur.n >= 3)]
        last_starter = (pg[(pg.pos == "G") & (pg.starter == True)].groupby("team").tail(1)  # noqa: E712
                        [["player_id", "name", "pos", "team"]])
        who = pd.concat([sk[["player_id", "name", "pos", "team"]], last_starter])
        fut = tg[~tg.played][["game_id", "date", "season", "team", "opp", "home"]].merge(who, on="team")
        fut["played"] = False
        pg = pd.concat([pg, fut], ignore_index=True)
    pg = pg.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)

    # ---- player features
    pg = pd.concat([pg, ewm_prior(pg, "player_id", FORM, "form_", HP)], axis=1)
    for c in ("toi", "sog", "pts", "saves"):
        pg[f"last5_{c}"] = pg.groupby("player_id")[c].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    pg["is_d"] = (pg.pos == "D").astype(float)
    pg["date_dt"] = pd.to_datetime(pg.date)
    pg["player_rest_days"] = (pg.date_dt - pg.groupby("player_id").date_dt.shift(1)).dt.days.clip(upper=21)
    pg["season_games"] = pg.groupby(["player_id", "season"]).cumcount()
    pg["career_games"] = pg.groupby("player_id").cumcount()
    pg = pg.merge(tg[["game_id", "team", "team_game_no", "rest_days", "b2b", "form_gf", "form_ga", "form_sf", "form_sa",
                      "opp_form_gf", "opp_form_ga", "opp_form_sf", "opp_form_sa", "opp_rest_days", "opp_b2b"]]
                  .rename(columns={"form_gf": "team_form_gf", "form_ga": "team_form_ga", "form_sf": "team_form_sf",
                                   "form_sa": "team_form_sa"}), on=["game_id", "team"], how="left")
    pg = pg.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    same = pg.groupby("player_id").season.shift(1) == pg.season
    pg["games_missed"] = np.where(same, (pg.team_game_no - pg.groupby("player_id").team_game_no.shift(1) - 1).clip(lower=0), np.nan)
    tg.drop(columns="date_dt").to_csv(PROCESSED / "team_games.csv", index=False)
    pg.drop(columns="date_dt").to_csv(PROCESSED / "player_games.csv", index=False)
    print(f"Compiler: {int(tg.played.sum() / 2)} games, {int((pg.played == True).sum())} player-games, "  # noqa: E712
          f"{int((pg.played == False).sum())} upcoming player rows")


if __name__ == "__main__":
    build()
