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


ABS_COLS = ["abs_pts", "abs_ast", "abs_reb", "abs_min", "abs_fga", "abs_n", "abs_top_pts"]
REGULAR_MINUTES = 20   # a "regular" averages at least this many minutes
RECENCY_GAMES = 12     # ... and played for the team within its last 12 games


def teammate_absence(pg, tg, out_ids):
    """What each team is missing in each game: the recent per-game production of its regulars who are absent.

    Finished games: a regular is absent if he has no played row in that game. Upcoming games: absent if the
    injury report lists him Out. A player who later appears for another team is dropped from the old team's
    regulars (traded). The production used is each player's exponentially weighted average including his
    last game, so nothing from the game itself or later leaks in."""
    hist = pg[pg.played == True].copy()  # noqa: E712
    hist = hist.sort_values(["player_id", "date", "game_id"])
    for c in ("min", "pts", "ast", "reb", "fga"):
        hist[f"post_{c}"] = hist.groupby("player_id")[c].transform(lambda s: s.ewm(halflife=HALFLIFE_PLAYER).mean())
    hist["next_team"] = hist.groupby("player_id").team.shift(-1)
    hist["traded"] = hist.next_team.notna() & (hist.next_team != hist.team)
    rows = []
    for (team, season), games in tg.groupby(["team", "season"]):
        games = games.sort_values("team_game_no")
        h = hist[(hist.team == team) & (hist.season == season)]
        by_game = {n: g for n, g in h.groupby("team_game_no")}
        state = {}  # player_id -> (last_n, post_min, post_pts, post_ast, post_reb, post_fga, traded)
        for g in games.itertuples():
            n = g.team_game_no
            present = set(by_game[n].player_id) if n in by_game else set()
            if g.played:
                absent = [v for pid, v in state.items() if pid not in present and not v[6] and v[1] >= REGULAR_MINUTES
                          and n - v[0] <= RECENCY_GAMES]
            else:
                absent = [v for pid, v in state.items() if pid in out_ids and not v[6] and v[1] >= REGULAR_MINUTES
                          and n - v[0] <= RECENCY_GAMES]
            rows.append({"game_id": g.game_id, "team": team,
                         "abs_pts": sum(v[2] for v in absent), "abs_ast": sum(v[3] for v in absent),
                         "abs_reb": sum(v[4] for v in absent), "abs_min": sum(v[1] for v in absent),
                         "abs_fga": sum(v[5] for v in absent), "abs_n": len(absent),
                         "abs_top_pts": max((v[2] for v in absent), default=0.0)})
            if n in by_game:
                for r in by_game[n].itertuples():
                    state[r.player_id] = (n, r.post_min, r.post_pts, r.post_ast, r.post_reb, r.post_fga, bool(r.traded))
    return pd.DataFrame(rows)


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
    # Same-opponent history: the player's average over his previous (up to 5) games against this opponent
    # (all seasons), and how far that sits from his current form. vs_n says how much history there is.
    pg = pg.sort_values(["player_id", "opp", "date", "game_id"]).reset_index(drop=True)
    byopp = pg.groupby(["player_id", "opp"])
    for c in ("min", "pts", "reb", "ast"):
        pg[f"vs_{c}"] = byopp[c].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    pg["vs_n"] = byopp["pts"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).count()).fillna(0)
    for c in ("pts", "reb", "ast"):
        pg[f"vs_{c}_diff"] = pg[f"vs_{c}"] - pg[f"form_{c}"]
    pg = pg.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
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
    inj_path = RAW / "injuries.json"
    out_ids = {r["player_id"] for r in json.loads(inj_path.read_text()) if str(r.get("status", "")).startswith("Out")} \
        if inj_path.exists() else set()
    pg = pg.merge(teammate_absence(pg, tg, out_ids), on=["game_id", "team"], how="left")
    tg.drop(columns="date_dt").to_csv(PROCESSED / "team_games.csv", index=False)
    pg.drop(columns="date_dt").to_csv(PROCESSED / "player_games.csv", index=False)
    print(f"Compiler: {int(tg.played.sum() / 2)} games, {int((pg.played == True).sum())} player-games, "  # noqa: E712
          f"{int((pg.played == False).sum())} upcoming player rows")


if __name__ == "__main__":
    build()
