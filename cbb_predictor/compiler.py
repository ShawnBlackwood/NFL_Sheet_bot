"""Compiler: cached games -> one feature row per game, point-in-time.

Teams play very uneven schedules, so raw averages mislead. Every team carries an offence and a defence rating (points above or below
the league average) updated game by game from the score against what the ratings expected, so a big win over a weak team moves little.
Ratings fade slightly at each new season (rosters turn over). All features use only games BEFORE the row's game, so the same table trains
the models and projects upcoming games."""
import gzip
import json

import numpy as np
import pandas as pd

from config import LEAGUES, PROCESSED, RAW

PRIOR = {"cbb": (71.0, 3.5), "wcbb": (63.0, 3.0)}  # league points per team per game, home edge (points of margin)
CARRY = 0.95  # tuned on 2025-26: team quality persists strongly year to year (0.5: MAE 11.2, 0.95: 10.5)
EW = 0.15


def build_league(league, carry=CARRY, k0=3, kfloor=0.06, save=True):
    P = LEAGUES[league]["periods"]
    games = list(json.load(gzip.open(RAW / f"games_{league}.json.gz", "rt")).values())
    up = json.loads((RAW / f"upcoming_{league}.json").read_text())
    for g in games:
        g["played"] = True
    for g in up:
        g["played"] = False
    games.sort(key=lambda g: (g["start_utc"], g["game_id"]))
    L, hfa = PRIOR[league]
    st, rows, season = {}, [], None

    def team(t):
        return st.setdefault(t["id"], {"off": 0.0, "dfn": 0.0, "n": 0, "last": None, "m": 0.0, "tot": 2 * L, "pf": L, "pa": L})

    def features(g, home, away):
        eff = 0.0 if g["neutral"] else hfa
        d = pd.Timestamp(g["date"])
        rest = lambda s: float(min((d - s["last"]).days, 10)) if s["last"] is not None else np.nan  # noqa: E731
        er_h, er_a = L + eff / 2 + home["off"] + away["dfn"], L - eff / 2 + away["off"] + home["dfn"]
        return {"game_id": g["game_id"], "season": g["season"], "date": g["date"], "start_utc": g["start_utc"], "played": g["played"],
                "home_id": g["home"]["id"], "away_id": g["away"]["id"], "home": g["home"]["name"], "away": g["away"]["name"],
                "home_abbr": g["home"]["abbr"], "away_abbr": g["away"]["abbr"], "neutral": int(g["neutral"]), "conf": int(g["conf"]),
                "rank_h": g["home"]["rank"], "rank_a": g["away"]["rank"], "off_h": home["off"], "dfn_h": home["dfn"], "off_a": away["off"],
                "dfn_a": away["dfn"], "n_h": home["n"], "n_a": away["n"], "m_h": home["m"], "m_a": away["m"], "tot_h": home["tot"],
                "tot_a": away["tot"], "pf_h": home["pf"], "pa_h": home["pa"], "pf_a": away["pf"], "pa_a": away["pa"],
                "rest_h": rest(home), "rest_a": rest(away), "league_avg": L, "hfa": eff, "er_home": er_h, "er_away": er_a,
                "month": d.month}

    for g in games:
        if g["season"] != season:  # new season: ratings fade, game counts reset
            season = g["season"]
            for s_ in st.values():
                s_["off"] *= carry
                s_["dfn"] *= carry
                s_["n"] = 0
        home, away = team(g["home"]), team(g["away"])
        row = features(g, home, away)
        h, a = g["home"], g["away"]
        for k in range(P):
            row[f"hp{k + 1}"], row[f"ap{k + 1}"] = h["lines"][k], a["lines"][k]
        row["hf"], row["af"] = h["score"], a["score"]
        row["ot"] = int(len(h["lines"]) > P)
        rows.append(row)
        # update ratings from the result
        eh, ea = h["score"] - row["er_home"], a["score"] - row["er_away"]
        kh, ka = max(kfloor, 1 / (home["n"] + k0)), max(kfloor, 1 / (away["n"] + k0))
        home["off"] += kh * eh
        away["dfn"] += ka * eh
        away["off"] += ka * ea
        home["dfn"] += kh * ea
        L += 0.002 * ((h["score"] + a["score"]) / 2 - L)
        if not g["neutral"]:  # home edge = what is left of the margin once the two teams' ratings are taken out
            strength = (row["off_h"] + row["dfn_a"]) - (row["off_a"] + row["dfn_h"])
            hfa = float(np.clip(hfa + 0.004 * ((h["score"] - a["score"]) - strength - hfa), 1.0, 5.5))
        for s_, pf, pa in ((home, h["score"], a["score"]), (away, a["score"], h["score"])):
            s_["n"] += 1
            s_["last"] = pd.Timestamp(g["date"])
            s_["m"] += EW * ((pf - pa) - s_["m"])
            s_["tot"] += EW * ((pf + pa) - s_["tot"])
            s_["pf"] += EW * (pf - s_["pf"])
            s_["pa"] += EW * (pa - s_["pa"])
    for g in up:  # upcoming games use the ratings as they stand now
        if g["season"] != season:
            continue
        rows.append(features(g, team(g["home"]), team(g["away"])))
    df = pd.DataFrame(rows)
    if not save:
        return df
    df.to_csv(PROCESSED / f"games_feat_{league}.csv", index=False)
    print(f"Compiler {league}: {int(df.played.eq(True).sum())} games, {int(df.played.eq(False).sum())} upcoming; "
          f"league avg {L:.1f} pts, home edge {hfa:.1f}")


def build():
    for league in LEAGUES:
        build_league(league)


if __name__ == "__main__":
    build()
