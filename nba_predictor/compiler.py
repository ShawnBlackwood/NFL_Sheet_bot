"""Compiler: cached box scores -> model-ready tables (point-in-time features only).

player_games.csv   one row per player per finished game, plus one row per rotation player for each
                   upcoming game, with rolling form, rest, back-to-back, availability and game context
team_games.csv     one row per team per game with rolling scoring form and the DraftKings margin

Every rolling feature uses only games BEFORE the row's game, so the same table trains the models
and projects upcoming games.
"""
import gzip
import json
import re

import numpy as np
import pandas as pd

from config import MIN_ROTATION_MINUTES, PROCESSED, RAW

HALFLIFE_PLAYER, HALFLIFE_TEAM = 8, 10
FORM = ["min", "pts", "reb", "ast", "tpm", "stl", "blk", "tov", "fga", "fta"]
LINE = re.compile(r"^([A-Z]{2,4})\s+([+-]?\d+(?:\.\d+)?)$")


def ewm_prior(df, by, cols, prefix, halflife):
    out = df.groupby(by, sort=False)[cols].transform(lambda s: s.shift(1).ewm(halflife=halflife, ignore_na=True).mean())
    out.columns = [f"{prefix}{c}" for c in cols]
    return out


def margin_for(team_abbr, details, spread_home=None):
    """Expected margin for a team from ESPN's 'MEM -2.5' style text (positive = favoured)."""
    if not details:
        return np.nan
    if details.upper() in ("EVEN", "PK", "PICK"):
        return 0.0
    m = LINE.match(details.strip())
    if not m:
        return np.nan
    fav, line = m.group(1), abs(float(m.group(2)))
    return line if fav == team_abbr else -line


def load():
    games = json.load(gzip.open(RAW / "games.json.gz", "rt"))
    upcoming = json.loads((RAW / "upcoming.json").read_text()) if (RAW / "upcoming.json").exists() else []
    return games, upcoming


def build():
    games, upcoming = load()
    trows, prows = [], []
    for g in games.values():
        ids = list(g["teams"])
        if len(ids) != 2 or any(g["teams"][t]["score"] is None for t in ids):
            continue
        for t in ids:
            o = ids[1] if t == ids[0] else ids[0]
            me, opp = g["teams"][t], g["teams"][o]
            trows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "team": me["abbr"],
                          "opp": opp["abbr"], "home": int(me["home"]), "pts_for": me["score"],
                          "pts_against": opp["score"], "exp_margin": margin_for(me["abbr"], g.get("details")),
                          "total_line": g.get("total"), "played": True})
        for p in g["players"]:
            if p.get("dnp") or not p.get("min"):
                continue
            me = g["teams"][p["team"]]
            opp = g["teams"][ids[1] if p["team"] == ids[0] else ids[0]]
            prows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "player_id": p["player_id"],
                          "player": p["name"], "team": me["abbr"], "opp": opp["abbr"], "home": int(me["home"]),
                          "starter": int(p["starter"]), "played": True,
                          **{k: p[k] for k in ("min", "pts", "reb", "ast", "tpm", "stl", "blk", "tov", "fga", "fta")}})
    for g in upcoming:
        for t, me in g["teams"].items():
            opp = next(v for k, v in g["teams"].items() if k != t)
            trows.append({"game_id": g["game_id"], "date": g["date"], "season": g["season"], "team": me["abbr"],
                          "opp": opp["abbr"], "home": int(me["home"]), "pts_for": np.nan, "pts_against": np.nan,
                          "exp_margin": margin_for(me["abbr"], g.get("details")), "total_line": g.get("total"),
                          "played": False})
    tg = pd.DataFrame(trows).sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    pg = pd.DataFrame(prows)

    # ---- team features
    tg["total_pts"] = tg.pts_for + tg.pts_against
    tg["date_dt"] = pd.to_datetime(tg.date)
    tg["rest_days"] = tg.groupby("team").date_dt.diff().dt.days.clip(upper=7)
    tg["b2b"] = (tg.rest_days == 1).astype(float).where(tg.rest_days.notna())
    tg["team_game_no"] = tg.groupby(["team", "season"]).cumcount()
    tg = pd.concat([tg, ewm_prior(tg, "team", ["pts_for", "pts_against", "total_pts"], "form_", HALFLIFE_TEAM)], axis=1)
    tg["implied_pts"] = (tg.total_line / 2 + tg.exp_margin / 2)
    opp_side = tg[["game_id", "team", "form_pts_against", "form_pts_for", "form_total_pts", "rest_days", "b2b"]].rename(
        columns={"team": "opp", "form_pts_against": "opp_form_allowed", "form_pts_for": "opp_form_scored",
                 "form_total_pts": "opp_form_total", "rest_days": "opp_rest_days", "b2b": "opp_b2b"})
    tg = tg.merge(opp_side, on=["game_id", "opp"], how="left")

    # ---- upcoming rotation players: anyone who averaged real minutes over the team's last 5 games
    if len(pg):
        last5 = pg.sort_values("date").groupby("player_id").tail(5)
        cur = last5.groupby(["player_id", "player"]).agg(team=("team", "last"), m=("min", "mean"), n=("min", "size"),
                                                          started=("starter", "mean"), last=("date", "max")).reset_index()
        cur = cur[(cur.m >= MIN_ROTATION_MINUTES - 2) & (cur.n >= 3)]
        cur = cur[pd.to_datetime(cur["last"]) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=21)]
        fut = tg[~tg.played][["game_id", "date", "season", "team", "opp", "home"]].merge(cur[["player_id", "player", "team"]], on="team")
        fut["played"] = False
        pg = pd.concat([pg, fut], ignore_index=True)
    pg = pg.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)

    # ---- player features
    pg["pra"], pg["pr"], pg["pa"], pg["ra"] = pg.pts + pg.reb + pg.ast, pg.pts + pg.reb, pg.pts + pg.ast, pg.reb + pg.ast
    pg["stocks"] = pg.stl + pg.blk
    pg = pd.concat([pg, ewm_prior(pg, "player_id", FORM + ["starter", "pra"], "form_", HALFLIFE_PLAYER)], axis=1)
    for c in ("min", "pts", "reb", "ast"):
        pg[f"last5_{c}"] = pg.groupby("player_id")[c].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    pg["date_dt"] = pd.to_datetime(pg.date)
    played = pg[pg.played == True]  # noqa: E712
    prev_date = played.groupby("player_id").date_dt.shift(1)
    pg["player_rest_days"] = (pg.date_dt - pg.groupby("player_id").date_dt.shift(1)).dt.days.clip(upper=21)
    pg["season_games"] = pg.groupby(["player_id", "season"]).cumcount()
    pg["career_games"] = pg.groupby("player_id").cumcount()
    pg = pg.merge(tg[["game_id", "team", "team_game_no", "rest_days", "b2b", "exp_margin", "total_line", "implied_pts",
                      "form_pts_for", "form_pts_against", "form_total_pts", "opp_form_allowed", "opp_form_scored",
                      "opp_form_total", "opp_rest_days", "opp_b2b"]].rename(columns={"form_pts_for": "team_form_pts",
                      "form_pts_against": "team_form_allowed", "form_total_pts": "team_form_total"}),
                  on=["game_id", "team"], how="left")
    pg = pg.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    same = pg.groupby("player_id").season.shift(1) == pg.season
    pg["games_missed"] = np.where(same, (pg.team_game_no - pg.groupby("player_id").team_game_no.shift(1) - 1).clip(lower=0), np.nan)
    pg["starter_last"] = pg.groupby("player_id").starter.shift(1)
    del prev_date
    tg.drop(columns="date_dt").to_csv(PROCESSED / "team_games.csv", index=False)
    pg.drop(columns="date_dt").to_csv(PROCESSED / "player_games.csv", index=False)
    print(f"Compiler: {int(tg.played.sum() / 2)} games, {int((pg.played == True).sum())} player-games, "  # noqa: E712
          f"{int((pg.played == False).sum())} upcoming player rows")


if __name__ == "__main__":
    build()
