"""Publisher — lays the compiled data and predictions out as spreadsheet tabs.

Always writes data/output/NFL_Matchup_Predictor.xlsx. If NFL_SPREADSHEET_ID is set and the
run can sign in to Google (keyless Workload Identity Federation, or a GOOGLE_CREDS_JSON key),
the same tabs are pushed to that Google Sheet.

Tabs the bot owns are rewritten on every run. Two tabs keep their history:
  Prediction Log  every game prediction, graded once the game is final
  Prop Log        every line typed into Prop Checker, graded once the game is final
Prop Checker itself is yours: the bot creates it once and never overwrites it.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (CURRENT_SEASON, GOOGLE_CREDS_JSON, MEMORY, OUTPUT, POLYMARKET_MIN_LIQUIDITY, PRIZEPICKS_BREAKEVEN,
                    PROCESSED, SEASONS, SPREADSHEET_ID)
from core.distributions import quantile  # noqa: F401
from core.gsheets import HEADER_FMT, clean, google_credentials, grid, keyless_available  # noqa: F401
from markets import NICKNAMES
from core.tz import et_naive_to_ct  # noqa: E402
from core.market import bet_verdict, pair_spread  # noqa: E402


LOG_TAB, PROP_LOG_TAB, CHECKER_TAB, MODELS_TAB = "Prediction Log", "Prop Log", "Prop Checker", "Stat Models"
PROJ_TAB = "Player Projections"
LOG_CSV, PROP_LOG_CSV = OUTPUT / "prediction_log.csv", OUTPUT / "prop_log.csv"
POWER_BE = PRIZEPICKS_BREAKEVEN["2-pick Power (3x)"]
FLEX_BE = PRIZEPICKS_BREAKEVEN["6-pick Flex"]
STAT_COLUMNS = {  # Prop Board label -> player_games column (for grading)
    "Pass Yards": "passing_yards", "Pass TDs": "passing_tds", "Pass Attempts": "attempts",
    "Pass Completions": "completions", "Interceptions": "passing_interceptions", "Pass+Rush Yds": "pass_rush_yards",
    "Rush Yards": "rushing_yards", "Rush Attempts": "carries", "Receptions": "receptions",
    "Receiving Yards": "receiving_yards", "Targets": "targets", "Rush+Rec Yds": "rush_rec_yards",
    "Rush+Rec TDs": "total_tds", "Fantasy Score": "fantasy_pp",
}
TAB_ORDER = ["Overview", "Picker Slips", "Picker Account", "Lines Inbox", "Picker Legs", "Suggested Picks", "Picks Record", "Best Bets", "Sink or Swim Upsets", "Sink or Swim Players", "Game Predictions", "Polymarket Edges", PROJ_TAB, CHECKER_TAB, PROP_LOG_TAB,
             "Learning",
             "Team Power", "Defense vs Position", "Injuries", "Model Accuracy", "Accuracy by Type", "Totals vs Market", "Accuracy by Division", MODELS_TAB, LOG_TAB]
PROJ_STATS = ["Pass Yards", "Pass TDs", "Pass Attempts", "Pass Completions", "Interceptions", "Pass+Rush Yds",
              "Rush Yards", "Rush Attempts", "Receptions", "Receiving Yards", "Targets", "Rush+Rec Yds", "Rush+Rec TDs"]


def r(x, n=1):
    return x.round(n) if hasattr(x, "round") else round(x, n)


def first_unplayed(df, key):
    """Each team's next-game row, which carries its up-to-date rolling form."""
    return df[(~df.played) & (df.season == CURRENT_SEASON)].sort_values("kickoff").groupby(key).head(1)


def quantiles(d: pd.DataFrame, z: float) -> np.ndarray:
    return np.array([float(quantile(k, c, s, z)) for k, c, s in zip(d.dist, d.center, d.scale)])

def latest_report(inj, week):
    """This week's injury report per team; falls back to last week's (marked) until it is published."""
    cur = inj[(inj.season == CURRENT_SEASON) & (inj.week <= week)].copy()
    cur = cur[cur.week == cur.groupby("team").week.transform("max")]
    cur["label"] = np.where(cur.week == week, cur.report_status, "Wk" + cur.week.astype(str) + ": " + cur.report_status.fillna(""))
    return cur


def injury_counts(inj, week):
    cur = latest_report(inj, week)
    cur = cur[cur.report_status.isin(["Out", "Doubtful"])]
    return cur.groupby("team").apply(
        lambda d: ("" if (d.week == week).all() else f"(Wk{d.week.iloc[0]}) ")
        + ", ".join(d.full_name.head(4)) + (f" +{len(d) - 4}" if len(d) > 4 else ""), include_groups=False)


# ----------------------------------------------------------------- game tabs
def head_to_head(games, a, b):
    m = games[games.played & (((games.home_team == a) & (games.away_team == b)) | ((games.home_team == b) & (games.away_team == a)))]
    if m.empty:
        return "No meetings"
    wins_a = int(((m.home_team == a) & (m.result > 0)).sum() + ((m.away_team == a) & (m.result < 0)).sum())
    return f"{a} {wins_a}-{len(m) - wins_a} ({len(m)} games since {min(SEASONS)})"


def game_tab(pred, games, inj, edges):
    week = int(pred.week.min())
    out_list = injury_counts(inj, week)
    pm = {}
    if len(edges):
        ml = edges[edges.type == "Moneyline"]
        pm = {(g, s): p for g, s, p in zip(ml.game, ml.side, ml.price)}
    nick = {v: k for k, v in NICKNAMES.items()}
    home_pick = pred.home_win_prob >= 0.5
    pick = np.where(home_pick, pred.home_team, pred.away_team)
    gname = pred.away_team + " @ " + pred.home_team
    pm_price = [pm.get((g, nick.get(t))) for g, t in zip(gname, pick)]
    t = pd.DataFrame({
        "Week": pred.week, "Date": pred.gameday, "Away": pred.away_team, "Home": pred.home_team,
        "Pick": pick, "Fair Win %": r(100 * np.maximum(pred.home_win_prob, 1 - pred.home_win_prob)),
        "Vegas No-Vig %": r(100 * np.where(home_pick, pred.vegas_home_prob, 1 - pred.vegas_home_prob)),
        "Polymarket Price ¢": [round(100 * p, 1) if p is not None else "" for p in pm_price],
        "Pred Score": [f"{a} {x:.0f} – {h} {y:.0f}" for a, x, h, y in zip(pred.away_team, pred.pred_away_score, pred.home_team, pred.pred_home_score)],
        "Fair Spread (home)": r(-pred.pred_margin), "Vegas Spread (home)": -pred.spread_line,
        "Stats-Only Spread (home)": r(-pred.model_result),
        "Fair Total": r(pred.pred_total), "Vegas Total": pred.total_line, "Stats-Only Total": r(pred.model_total),
        "Away Elo": r(pred.away_elo, 0), "Home Elo": r(pred.home_elo, 0),
        "Away Off EPA/play": r(pred.a_form_off_epa_play, 3), "Home Off EPA/play": r(pred.h_form_off_epa_play, 3),
        "Away Def EPA/play": r(pred.a_form_def_epa_play, 3), "Home Def EPA/play": r(pred.h_form_def_epa_play, 3),
        "Away Rest": pred.away_rest, "Home Rest": pred.home_rest, "Division": pred.div_game.map({1: "Yes", 0: ""}),
        "Roof": pred.roof, "Temp": pred.temp, "Wind": pred.wind,
        "Head-to-Head": [head_to_head(games, a, h) for a, h in zip(pred.away_team, pred.home_team)],
        "Away Out/Doubtful": pred.away_team.map(out_list).fillna(""),
        "Home Out/Doubtful": pred.home_team.map(out_list).fillna(""),
    })
    return t.sort_values("Date")


def edges_tab(edges):
    if edges.empty:
        return pd.DataFrame({"Note": ["No Polymarket data this run"]})
    edges = edges.assign(spread=pair_spread(edges.market_id, edges.price))
    # the same bet rule as the NBA, NHL and college bots: judged on the chance anchored by each market kind's learned weight
    import bot_learner
    from core.market import blend, fair_price, load_rule
    dec = bot_learner.state()["decisions"]
    load_rule(bot_learner.MEMORY / "bet_rule.json")
    w = edges.type.map(dec.get("market_weight_by_type", {})).fillna(dec.get("market_weight", 0.35)).astype(float)
    edges["bet"] = bet_verdict(edges.model_prob, edges.price, edges.spread, blend(edges.model_prob, fair_price(edges.market_id, edges.price), w))
    e = edges[edges.edge >= 0.01]  # at least 1 point of edge
    e = pd.concat([e[e.type != "Player Prop"].head(60), e[e.type == "Player Prop"].head(30)])
    # Games in kickoff order; within a kickoff, sides that pass the bet rule first, then biggest edge.
    e = e.assign(_b=e.bet.eq("Bet")).sort_values(["kickoff", "_b", "edge"], ascending=[True, False, False], kind="stable")
    return pd.DataFrame({
        "Game": e.game, "Kickoff": e.kickoff, "Type": e.type, "Bet": e.side,
        "Fair %": r(100 * e.model_prob), "Price ¢": r(100 * e.price), "Edge (pts)": r(100 * e.edge),
        "Pays per $1": (1 / e.price).round(2), "Bet?": e.bet,
        "Liquidity $": e.liquidity, "Note": e.note.fillna(""),
        "Prices As Of (UTC)": e.prices_as_of.str[:16].str.replace("T", " "),
    })

def eligible_players(proj, inj):
    week = int(proj.week.min())
    rep = latest_report(inj, week).dropna(subset=["report_status"]).drop_duplicates("gsis_id").set_index("gsis_id")
    proj = proj.assign(status=proj.player_id.map(rep.label).fillna(""))
    main_qb = proj[proj.position == "QB"].sort_values("form_attempts").groupby("team").tail(1).index
    keep = proj.index.isin(main_qb) | ((proj.position != "QB") & (proj.form_fantasy_pp >= 3))
    return proj[keep]


def player_tab(proj, dists, players_all):
    """One row per player. The stat columns are named exactly like the Prop Checker stats,
    because Prop Checker looks projections up by player name and column header."""
    fs = dists[dists.stat == "Fantasy Score"].drop_duplicates("player_id").set_index("player_id").reindex(proj.player_id)
    fs = fs.fillna({"dist": "normal", "center": 0, "scale": 1})
    vs = (players_all[players_all.played == True]  # noqa: E712
          .groupby(["player_id", "opponent_team"]).fantasy_pp.agg(["mean", "size"]))
    hist = [f"{vs.loc[(pid, o), 'mean']:.1f} ({int(vs.loc[(pid, o), 'size'])} g)" if (pid, o) in vs.index else ""
            for pid, o in zip(proj.player_id, proj.opponent_team)]
    label_to_col = {v: f"proj_{k}" for k, v in {**{c: l for l, c in STAT_COLUMNS.items()}}.items()}

    def col(label, n=1):
        name = label_to_col[label]
        return r(proj[name], n).values if name in proj else np.nan

    t = pd.DataFrame({
        "Player": proj.player_display_name.values, "Pos": proj.position.values, "Team": proj.team.values,
        "Opp": proj.opponent_team.values, "Home": np.where(proj.is_home == 1, "Home", "Away"), "Status": proj.status.values,
        "Fantasy Score": col("Fantasy Score"),
        "Floor (p10)": r(quantiles(fs, -1.2816)), "Ceiling (p90)": r(quantiles(fs, 1.2816)),
        "Anytime TD %": r(100 * proj.anytime_td_prob, 0).values,
        # learned from graded games (core.injury): how much a QB or RB on this week's injury report is projected to lose on
        # his headline stat (pass yards / rush yards); already in every projection below
        "Injury impact %": proj.injury_impact_pct.where(proj.injury_impact_pct != 0).values if "injury_impact_pct" in proj else np.nan,
    })
    for label in PROJ_STATS:
        t[label] = col(label, 2 if label in ("Pass TDs", "Interceptions", "Rush+Rec TDs") else 1)
    t = pd.concat([t, pd.DataFrame({
        "Recent Fantasy (wtd)": r(proj.form_fantasy_pp).values, "Last 3 Fantasy": r(proj.last3_fp).values,
        "Snap %": r(100 * proj.form_offense_pct, 0).values, "Target Share %": r(100 * proj.form_target_share).values,
        "Carry Share %": r(100 * proj.form_carry_share).values,
        "Team Vacated Targets %": r(100 * proj.vacated_target_share).values,
        "Team Vacated Carries %": r(100 * proj.vacated_carry_share).values,
        "Opp PPR Allowed vs Pos": r(proj.dvp_fantasy_points_ppr).values, "Opp vs League Avg": r(proj.dvp_fp_vs_avg).values,
        "Team Implied Pts": r(proj.vegas_implied).values, "Avg Fantasy vs This Opp": hist,
    })], axis=1)
    return t.sort_values("Fantasy Score", ascending=False)

def models_tab(stat_models, pp_margin):
    """Distribution settings per position group and stat, plus the PrizePicks break-even inputs.
    Prop Checker turns a projection into a full outcome distribution with these numbers."""
    m = stat_models.copy()
    t = pd.DataFrame({
        "Group": m.group, "Stat": m.stat, "Distribution": m.dist,
        "Center a": r(m.a, 4), "Center b": r(m.b, 4), "Spread c": r(m.c, 4), "Spread d": r(m.d, 4),
        "Spread Floor": r(m.floor, 4),
        "Key": [f"=A{i}&\"|\"&B{i}" for i in range(2, len(m) + 2)],
    }).reset_index(drop=True)
    t[""], t["Input"], t["Value"] = "", "", pd.Series([""] * len(t), dtype=object)
    t = t.astype(object)
    inputs = [("Required lean %, 2-pick Power", "=L5+L7"),
              ("Required lean %, 5-6 pick Flex", "=L6+L7"),
              ("", ""),
              ("Break-even per pick, 2-pick Power (3x)", POWER_BE),
              ("Break-even per pick, 5-6 pick Flex", FLEX_BE),
              ("Safety margin (learned by the bot from your Prop Log)", round(float(pp_margin), 4)),
              ("Source: PrizePicks payout tables; check current payouts in the app", "")]
    for i, (label, val) in enumerate(inputs):
        t.loc[i, "Input"], t.loc[i, "Value"] = label, val
    return t

CHECKER_COLS = ["Player", "Stat", "Line", "Lean", "Lean %", "Over %", "Under %", "Projection", "Fair Line",
                "Clears 2-Pick Power", "Clears Flex", "Pos", "Group", "Model Row", "Dist", "x", "Center", "Spread"]


def checker_row(i, player="", stat="", line=""):
    P, M = f"'{PROJ_TAB}'", f"'{MODELS_TAB}'"
    return [
        player, stat, line,
        f'=IF($F{i}="",IF($L{i}="not found","player not found",IF(AND($A{i}<>"",$B{i}<>"",$N{i}=""),"no model for this stat","")),IF($F{i}>=0.5,"OVER","UNDER"))',
        f'=IF($F{i}="","",MAX($F{i},$G{i}))',
        f'=IF(OR($C{i}="",$Q{i}=""),"",IF($O{i}="poisson",1-POISSON(FLOOR($C{i},1),MAX($Q{i},0.0001),TRUE),'
        f'IF($O{i}="sqrtnormal",1-NORMDIST(SQRT(MAX($C{i},0)),$Q{i},$R{i},TRUE),1-NORMDIST($C{i},$Q{i},$R{i},TRUE))))',
        f'=IF($F{i}="","",1-$F{i})',
        f'=IF($N{i}="","",IFERROR(INDEX({P}!$A:$AZ,MATCH($A{i},{P}!$A:$A,0),MATCH($B{i},{P}!$1:$1,0)),""))',
        f'=IF($Q{i}="","",IF($O{i}="sqrtnormal",$Q{i}^2,$Q{i}))',
        f'=IF($E{i}="","",IF($E{i}>={M}!$L$2,"YES","no"))',
        f'=IF($E{i}="","",IF($E{i}>={M}!$L$3,"YES","no"))',
        f'=IF($A{i}="","",IFERROR(INDEX({P}!$B:$B,MATCH($A{i},{P}!$A:$A,0)),"not found"))',
        f'=IF(OR($L{i}="",$L{i}="not found"),"",IF($L{i}="QB","QB",IF($L{i}="RB","RB","WR/TE")))',
        f'=IF(OR($M{i}="",$B{i}=""),"",IFERROR(MATCH($M{i}&"|"&$B{i},{M}!$I:$I,0),""))',
        f'=IF($N{i}="","",INDEX({M}!$C:$C,$N{i}))',
        f'=IF(OR($H{i}="",$O{i}=""),"",IF($O{i}="sqrtnormal",SQRT(MAX($H{i},0)),MAX($H{i},0)))',
        f'=IF($P{i}="","",MAX(INDEX({M}!$D:$D,$N{i})+INDEX({M}!$E:$E,$N{i})*$P{i},0))',
        f'=IF($P{i}="","",MAX(INDEX({M}!$F:$F,$N{i})+INDEX({M}!$G:$G,$N{i})*$P{i},INDEX({M}!$H:$H,$N{i})))',
    ]


def checker_tab(projections, n_rows=200):
    """You fill Player / Stat / Line (yellow). Formulas (Google Sheets and Excel) do the rest,
    from the Player Projections and Stat Models tabs."""
    examples = []
    for stat in ["Pass Yards", "Receiving Yards", "Rush Yards", "Receptions"]:
        top = projections.sort_values(stat, ascending=False).head(1)
        for _, b in top.iterrows():
            examples.append((b.Player, stat, float(np.floor(b[stat] * 0.9)) + 0.5))
    rows = [checker_row(i, *(examples[i - 2] if i - 2 < len(examples) else ())) for i in range(2, n_rows + 2)]
    return pd.DataFrame(rows, columns=CHECKER_COLS)

def suggested_picks_tab():
    path = OUTPUT / "suggested_picks.csv"
    s = pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else pd.DataFrame()
    if s.empty:
        return pd.DataFrame({"Note": ["No pick clears the required lean this week yet. That is a normal result."]})
    # In the order the games kick off, strongest lean first within each kickoff.
    s = s[s.result.isin(["pending", "HIT", "MISS", "PUSH", "VOID"])].sort_values(["kickoff", "lean_pct"], ascending=[True, False])
    return pd.DataFrame({
        "Player": s.player, "Team": s.team, "Opp": s.opp, "Kickoff (CT)": et_naive_to_ct(s.kickoff).values, "Stat": s.stat,
        "Pick": s.pick, "Line": s.line, "Lean %": s.lean_pct, "Projection": s.projection, "Line Source": s.line_source,
        "Market Over %": s.market_over_pct, "Note": s.note.fillna(""), "First Suggested (UTC)": s.first_suggested,
        "Result": s.result, "Actual": s.actual,
    })


def picks_record_tab():
    path = OUTPUT / "picks_record.csv"
    s = pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else pd.DataFrame()
    if s.empty:
        return pd.DataFrame({"Note": ["No suggested picks have been made yet"]})
    s = s.sort_values(["season", "week", "lean_pct"], ascending=[False, False, False])
    return pd.DataFrame({
        "Week": s.week, "Player": s.player, "Team": s.team, "Opp": s.opp, "Stat": s.stat, "Pick": s.pick,
        "Line": s.line, "Lean %": s.lean_pct, "Actual": s.actual, "Result": s.result, "Line Source": s.line_source,
        "Projection": s.projection, "First Suggested (UTC)": s.first_suggested,
    })


def picks_record_line():
    path = OUTPUT / "picks_record.csv"
    s = pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else pd.DataFrame()
    g = s[s.result.isin(["HIT", "MISS"])] if len(s) else s
    if g.empty:
        return "no graded picks yet"
    return (f"{(g.result == 'HIT').sum()}-{(g.result == 'MISS').sum()} ({100 * (g.result == 'HIT').mean():.1f}%; "
            f"2-pick Power break-even {POWER_BE:.1%})")


def best_bets_tab():
    """Best Bets: the next gameday's plays (Picker slips, Suggested Picks, game picks) plus this
    week's Polymarket Best Bets. The Picker rewrites it too, so its slips are always current."""
    from bot_preview import gameday_tab
    from config import MEMORY
    return gameday_tab(MEMORY)


def learning_tab():
    path = OUTPUT / "learning_report.csv"
    t = pd.read_csv(path) if path.exists() else pd.DataFrame({"Note": ["Learner has not run yet"]})
    from core import injury
    from config import MEMORY
    rows = injury.rows(injury.load(MEMORY / "injury_effect.json"))
    return pd.concat([t, pd.DataFrame(rows)], ignore_index=True) if rows else t


def team_tab(tg):
    snap = first_unplayed(tg, "team").set_index("team")
    cur = tg[(tg.season == CURRENT_SEASON) & tg.played]
    rec = cur.groupby("team").agg(W=("win", lambda s: int((s == 1).sum())), L=("win", lambda s: int((s == 0).sum())),
                                  PF=("points_for", "mean"), PA=("points_against", "mean"))
    elo = pd.read_csv(PROCESSED / "elo_current.csv", index_col="team").elo
    t = rec.join(snap[["form_off_epa_play", "form_def_epa_play", "form_points_for", "form_points_against",
                       "form_turnovers", "form_takeaways"]]).join(elo).reset_index()
    out = pd.DataFrame({
        "Team": t.team, "Elo": r(t.elo, 0), "Record": t.W.astype(str) + "-" + t.L.astype(str),
        "PPG": r(t.PF), "Opp PPG": r(t.PA), "Point Diff/G": r(t.PF - t.PA),
        "Recent Off EPA/play": r(t.form_off_epa_play, 3), "Recent Def EPA/play": r(t.form_def_epa_play, 3),
        "Off Rank": t.form_off_epa_play.rank(ascending=False).astype("Int64"),
        "Def Rank": t.form_def_epa_play.rank(ascending=True).astype("Int64"),
        "Recent PPG": r(t.form_points_for), "Recent Opp PPG": r(t.form_points_against),
        "Turnovers/G (recent)": r(t.form_turnovers, 2), "Takeaways/G (recent)": r(t.form_takeaways, 2),
    })
    out.insert(0, "Power Rank", out.Elo.rank(ascending=False, method="first").astype(int))
    return out.sort_values("Power Rank")


def dvp_tab(dvp):
    dvp = dvp.copy()
    dvp["kickoff"] = pd.to_datetime(dvp.kickoff)
    dvp["season"] = dvp.kickoff.dt.year.where(dvp.kickoff.dt.month >= 8, dvp.kickoff.dt.year - 1)
    snap = first_unplayed(dvp, ["defense", "position"])
    wide = snap.pivot(index="defense", columns="position", values="dvp_fantasy_points_ppr")
    t = pd.DataFrame({"Defense": wide.index})
    for pos in ["QB", "RB", "WR", "TE"]:
        t[f"{pos} PPR Allowed"] = r(wide[pos].values)
        t[f"{pos} Rank (1=toughest)"] = wide[pos].rank(ascending=True).astype("Int64").values
    return t.sort_values("Defense")


def injury_tab(inj):
    cur = inj[inj.season == CURRENT_SEASON]
    if cur.empty:
        return pd.DataFrame()
    latest = cur.groupby("team").week.transform("max")
    cur = cur[(cur.week == latest) & cur.report_status.notna()]
    return cur.rename(columns={"team": "Team", "week": "Week", "full_name": "Player", "position": "Pos",
                               "report_status": "Status", "report_primary_injury": "Injury",
                               "practice_status": "Practice"})[["Team", "Week", "Player", "Pos", "Status", "Injury", "Practice"]] \
        .sort_values(["Team", "Status"])


def accuracy_tab(report):
    t = report["team"]
    rows = [
        ["Games", "Margin error (pts, avg)", t["result"]["cv_mae_blend"], t["result"]["cv_mae_vegas"], "Vegas spread", t["result"]["games"], "", ""],
        ["Games", "Total error (pts, avg)", t["total"]["cv_mae_blend"], t["total"]["cv_mae_vegas"], "Vegas total", t["total"]["games"], "", ""],
        ["Games", "Stats-only margin error (pts)", t["result"]["cv_mae_model"], t["result"]["cv_mae_vegas"], "Vegas spread", t["result"]["games"], "", ""],
        ["Games", "Win prob Brier (lower=better)", t["win_prob"]["brier_model"], t["win_prob"]["brier_vegas_novig"], "Vegas no-vig", t["win_prob"]["games"], "", ""],
        ["Games", "Winner accuracy", t["win_prob"]["winner_accuracy"], t["win_prob"]["vegas_winner_accuracy"], "Vegas favorite", t["win_prob"]["games"], "", ""],
        ["Games", "Weight on stats model vs Vegas (margin | total)", t["result"]["model_weight"], t["total"]["model_weight"], "learned by cross-validation", "", "", ""],
    ]
    for k, v in report["players"].items():
        rows.append(["Props", f"{k}: probability Brier (lower=better)", v["brier"], v["brier_coinflip"],
                     "base rate" if "Anytime" in k else "coin flip", v["rows"], v["confident_picks"], v["confident_hit_rate"]])
    df = pd.DataFrame(rows, columns=["Area", "Metric", "Model", "Benchmark", "Benchmark Is", "Sample",
                                     "Confident Picks (≥58%)", "Confident Hit Rate"])
    for c in ["Model", "Benchmark", "Confident Hit Rate"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    return df


def division_tab():
    """Game winners right % and Suggested Picks hit %, by conference and division (a game counts for both teams' groups)."""
    from core import divisions
    groups = divisions.pro_groups(divisions.NFL)
    parts = []
    gp = MEMORY / "game_predictions.csv.gz"
    if gp.exists():
        g = pd.read_csv(gp)
        g = g[g.actual_margin.notna() & (g.actual_margin != 0) & (g.source == "live")].copy()
        if len(g):
            g["right"] = ((g.home_win_prob > 0.5) == (g.actual_margin > 0)).astype(float)
            g["conf"] = np.maximum(g.home_win_prob, 1 - g.home_win_prob)
            g["ats"] = np.where(g.vegas_spread.notna() & ((g.pred_margin - g.vegas_spread).abs() >= 0.5) & (g.actual_margin != g.vegas_spread),
                                (np.sign(g.pred_margin - g.vegas_spread) == np.sign(g.actual_margin - g.vegas_spread)).astype(float), np.nan)
            parts.append(divisions.table(g, ["home", "away"], {"Game winners right": ("right", "conf"),
                                                               "Spread side right (bot vs Vegas line)": ("ats", None)}, groups))
    sp = MEMORY / "suggested_picks.csv.gz"
    if sp.exists():
        s = pd.read_csv(sp)
        s = s[s.result.isin(["HIT", "MISS"])].copy()
        if len(s):
            s["right"] = (s.result == "HIT").astype(float)
            s["conf"] = s.lean_pct / 100
            parts.append(divisions.table(s, ["team"], {"Suggested picks hit": ("right", "conf")}, groups))
    parts = [p for p in parts if "Note" not in p.columns]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Note": ["Nothing graded yet."]})


def totals_tab():
    """Totals vs Market: the bot's own game total (stats model, before the game) against the Vegas total, and its chance on every
    near-even Polymarket total line it priced, graded on the final score."""
    from core import totals
    gp, mb = MEMORY / "game_predictions.csv.gz", MEMORY / "market_bets.csv.gz"
    g = pd.read_csv(gp) if gp.exists() else pd.DataFrame()
    parts = {}
    if len(g):
        v = g[g.stats_total.notna() & g.vegas_total.notna()]
        parts["Vegas total"] = pd.DataFrame({"line": v.vegas_total, "p_bot": totals.p_over_normal(v.stats_total, v.vegas_total, 13.0),
                                             "actual": v.actual_total, "group": v.source.map({"live": "Logged live", "backfill": "Backfilled"}),
                                             "game": v.game_id, "book": True})
    m = pd.read_csv(mb) if mb.exists() and len(g) else pd.DataFrame()
    if len(m):
        m = m[(m.type == "Total") & m.entry_prob.notna() & m.entry_price.between(0.20, 0.80)].drop_duplicates("market_id")
        over = m.s_dir > 0
        act = g.drop_duplicates("game_id").set_index("game_id").actual_total
        parts["Polymarket"] = pd.DataFrame({"line": m.s_line, "p_bot": np.where(over, m.entry_prob, 1 - m.entry_prob),
                                            "p_mkt": np.where(over, m.entry_price, 1 - m.entry_price), "actual": m.game_id.map(act),
                                            "game": m.game_id, "book": False})
    if not parts:
        return totals.report(pd.DataFrame(columns=["line", "p_bot", "actual"]))
    return totals.report_sources(parts, note="Bot total: the stats model's own projection (it never sees the line), normal with sd 13 points. "
                         "Vegas lines are priced at -110 (52.4% to break even); Polymarket lines (20-80 cent lines only, so long-shot "
                         "alternate lines don't pad it) at the price the bot first saw.")


def type_tab():
    """Accuracy by prediction type: outcome, spread, total, team total and player props (by stat), from the bot's own game and
    projection logs, its Suggested Picks, every Polymarket line it priced (near-even lines only), and the picker's slip legs."""
    from core import bytype
    rows = []
    gp = MEMORY / "game_predictions.csv.gz"
    g = pd.read_csv(gp) if gp.exists() else pd.DataFrame()
    if len(g):
        g = g[g.actual_margin.notna() & (g.source == "live")].copy()
    mb = MEMORY / "market_bets.csv.gz"
    m = pd.read_csv(mb) if mb.exists() else pd.DataFrame()
    if len(m):
        m = m[m.result.notna() & m.entry_prob.notna() & m.entry_price.between(0.30, 0.70)].drop_duplicates("market_id")
        m["right"] = bytype.lean_right(m.entry_prob, m.result)
        m["conf"] = np.maximum(m.entry_prob, 1 - m.entry_prob)
    pm_means = "The side of a Polymarket line the bot gave over 50% hit (lines priced 30-70 cents only, so long-shot alternate lines don't pad it)"

    def pm(kind):
        return m[m.type == kind] if len(m) else m

    if len(g):
        y = np.where(g.actual_margin == 0, np.nan, (g.actual_margin > 0).astype(float))
        rows.append(bytype.row("Live", "Outcome", "Game winner (bot's win chance)", bytype.lean_right(g.home_win_prob, y),
                               np.maximum(g.home_win_prob, 1 - g.home_win_prob), means="The team the bot gave over 50% won"))
    if len(pm("Moneyline")):
        x = pm("Moneyline")
        rows.append(bytype.row("Live", "Outcome", "Polymarket moneylines", x.right, x.conf, means=pm_means))
    if len(g):
        ats = np.where(g.vegas_spread.notna() & ((g.stats_margin - g.vegas_spread).abs() >= 0.5) & (g.actual_margin != g.vegas_spread),
                       (np.sign(g.stats_margin - g.vegas_spread) == np.sign(g.actual_margin - g.vegas_spread)).astype(float), np.nan)
        rows.append(bytype.row("Live", "Spread", "Stats model vs the Vegas spread", ats, None, (g.actual_margin - g.pred_margin).abs(), "points",
                               "Where the stats-only margin differed from Vegas by half a point or more, the side it implied covered; "
                               "miss = points the sheet's Fair Spread was off the final margin"))
    if len(pm("Spread")):
        x = pm("Spread")
        rows.append(bytype.row("Live", "Spread", "Polymarket spreads", x.right, x.conf, means=pm_means))
    if len(g):
        ou = np.where(g.vegas_total.notna() & ((g.stats_total - g.vegas_total).abs() >= 0.5) & (g.actual_total != g.vegas_total),
                      (np.sign(g.stats_total - g.vegas_total) == np.sign(g.actual_total - g.vegas_total)).astype(float), np.nan)
        rows.append(bytype.row("Live", "Total points", "Stats model vs the Vegas total", ou, None, (g.actual_total - g.pred_total).abs(), "points",
                               "Where the stats-only total differed from Vegas by half a point or more, its over/under side hit; miss = points the sheet's Fair Total was off the final total"))
    if len(pm("Total")):
        x = pm("Total")
        rows.append(bytype.row("Live", "Total points", "Polymarket totals", x.right, x.conf, means=pm_means))
    if len(g):
        tt = pd.concat([((g.pred_total + g.pred_margin) / 2 - (g.actual_total + g.actual_margin) / 2).abs(),
                        ((g.pred_total - g.pred_margin) / 2 - (g.actual_total - g.actual_margin) / 2).abs()])
        rows.append(bytype.row("Live", "Team total", "Team points (bot's margin and total)", miss=tt, unit="points",
                               means="How far each team's predicted points were from its final points"))
    if len(pm("Team Total")):
        x = pm("Team Total")
        rows.append(bytype.row("Live", "Team total", "Polymarket team totals", x.right, x.conf, means=pm_means))
    sp = MEMORY / "suggested_picks.csv.gz"
    s = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    if len(s):
        s = s[s.result.isin(["HIT", "MISS"])].copy()
        s["right"], s["conf"] = (s.result == "HIT").astype(float), s.lean_pct / 100
        s["miss"] = (s.actual.astype(float) - s.projection.astype(float)).abs()
        rows += bytype.by_detail("Live", "Player props · Suggested Picks", s, "stat", "right", "conf", "miss",
                                 {k: k.lower() for k in s.stat.dropna().unique()}, "A Suggested Pick hit")
    x = pm("Player Prop")
    if len(x):
        rows += bytype.by_detail("Live", "Player props · Polymarket lines", x, "s_stat", "right", "conf", means=pm_means)
    pp = MEMORY / "prop_predictions.csv.gz"
    if pp.exists():
        q = pd.read_csv(pp, usecols=["stat", "projection", "actual", "source", "status"])
        q = q[(q.source == "live") & (q.status == "graded") & q.actual.notna()].copy()
        if len(q):
            q["miss"] = (q.actual - q.projection).abs()
            rows += bytype.by_detail("Live", "Player projections", q, "stat", None, miss="miss",
                                     unit={k: k.lower() for k in q.stat.dropna().unique()},
                                     means="How far every projected player's number was from the box score")
    legs = bytype.slip_legs(MEMORY / "picker_slips.csv.gz")
    if len(legs):
        rows += bytype.by_detail("Live", "Picker slip legs", legs, "stat", "right", "conf", means="A leg the picker put in a placed slip hit")
    return bytype.frame(rows)


def overview_tab(report, manifest, week, prop_log):
    t = report["team"]
    graded = prop_log[prop_log.result.isin(["HIT", "MISS"])] if len(prop_log) else prop_log
    record = (f"{(graded.result == 'HIT').sum()}-{(graded.result == 'MISS').sum()} "
              f"({100 * (graded.result == 'HIT').mean():.1f}%)" if len(graded) else "no graded picks yet")
    return pd.DataFrame([
        ["Last updated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")],
        ["Data collected (UTC)", manifest.get("collected_at", "")[:16].replace("T", " ")],
        ["Seasons in data", f"{min(SEASONS)}–{max(SEASONS)}"],
        ["Predicting", f"{CURRENT_SEASON} Week {week}"],
        ["Bot's Suggested Picks record", picks_record_line()],
        ["Your Prop Checker record", record],
        ["", ""],
        ["How to use: PrizePicks", "Type Player / Stat / Line into the yellow cells of Prop Checker (player names as in Player "
                                   "Projections; Stat has a dropdown). A pick clears when Lean % beats the break-even "
                                   f"({POWER_BE:.1%} per pick for 2-pick Power, ~{FLEX_BE:.1%} for 5-6 pick Flex) plus the "
                                   "safety margin the bot learns from your Prop Log (see Stat Models). Below that, skip."],
        ["How to use: Polymarket", "Polymarket Edges lists bets where the fair probability beats the price to buy. "
                                    "Edge is before Polymarket's fees; game markets are shown only with "
                                    f"≥ ${POLYMARKET_MIN_LIQUIDITY:,.0f} liquidity. Player-prop markets there are very thin."],
        ["Fair game odds", f"Vegas line + {t['result']['model_weight']:.0%} weight on the stats model (weight learned from "
                           f"~{t['result']['games']:,} games), using the real historical spread of outcomes (keeps key numbers 3 and 7)."],
        ["Prop probabilities", "Gradient-boosted projections plus a fitted outcome distribution per stat (skewed for yardage). "
                               "Model Accuracy shows how often ≥58% picks hit on held-out games."],
        ["How the bots learn", "Every prediction is stored and graded after the game (see Learning). A per-stat correction "
                               "for predictions that run high, low, too tight or too wide goes live only after it beats the "
                               "baseline in a week-by-week self-test. Weekly, five model settings compete on games they were "
                               "not trained on and a challenger replaces the champion only if it is at least 1% better. Bet "
                               "thresholds tighten if Best Bets lose money or the price moves against them, and relax when "
                               "they win with good closing prices."],
        ["", ""],
        ["Picker Slips", "Slips the Picker bot builds (2-6 picks, Power or Flex) with a risk grade: Green = 45%+ chance of "
                         "profit, Yellow = 25-45%, Red = under 25%. Proposed early, placed within 24 hours of the first "
                         "kickoff, then graded. A table: rows are colour coded by risk. The same slip is played on PrizePicks "
                         "(Power/Flex), Underdog (Standard/Insured, only when its payouts make it profitable on average) "
                         "and Polymarket (as single contracts)."],
        ["Picker Account", "Three simulated accounts (PrizePicks, Underdog and Polymarket), reset to $10 on Dec 3, 2026: balance, profit and loss, "
                           "ROI, losses, largest drop, results by risk level, and the full ledger"],
        ["Lines Inbox", "Paste your PrizePicks board here (Player / Stat / Line). The Picker scores every line and builds "
                        "slips from them; if it is empty it uses the Suggested Picks lines. The bot never overwrites it."],
        ["Picker Legs", "Every line the Picker scored, with its chance, projection and the nearest Polymarket line and price"],
        ["Suggested Picks", "Player-prop picks the bot makes this week: only those whose lean clears the 2-pick Power break-even plus the "
                            "learned safety margin, against Polymarket's line or the player's recent median. Stored before kickoff."],
        ["Picks Record", "Every suggested pick, graded HIT / MISS / PUSH / VOID from the final box score. Picks withdrawn before "
                         "kickoff are not graded. The hit rate feeds back into the safety margin."],
        ["Best Bets", "The next gameday's best plays in one place: the Picker's slips (risk, bank money, expected payout), "
                      "the strongest Suggested Picks, game picks, and this week's Polymarket Best Bets (learned edge threshold, "
                      "fractional Kelly stake on a $100 bank, never under $1). Refreshed by every bot run."],
        ["Learning", "Scoreboard of graded predictions, learned corrections, champion models and the decision thresholds"],
        ["Game Predictions", "Pick, fair win %, Vegas no-vig %, Polymarket price, fair / Vegas / stats-only spread and total, form, weather, head-to-head, injuries"],
        ["Polymarket Edges", "Polymarket NFL markets with at least 1 point of edge vs fair value, best first (game markets priced 10-90¢; player props need $100+ liquidity)"],
        ["Player Projections", "Projected average for every PrizePicks stat, fantasy floor/ceiling, anytime TD %, snap %, usage, vacated teammate usage, matchup"],
        ["Prop Checker", "Your workspace: enter PrizePicks lines, get over/under %, fair line and whether it beats break-even (the bot never overwrites it)"],
        ["Prop Log", "Every line you checked, auto-graded after the game, so you can see your real hit rate"],
        ["Team Power / Defense vs Position / Injuries", "Context for matchups"],
        ["Model Accuracy", "Held-out accuracy and calibration, vs Vegas and coin-flip benchmarks"],
        ["Stat Models", "Outcome-distribution settings per stat (used by Prop Checker) and the PrizePicks break-even inputs"],
        ["Prediction Log", "Every game prediction, auto-graded"],
        ["", ""],
        ["Important", "Back-tested hit rates use lines built from player averages; real PrizePicks lines are sharper, so expect lower. Polymarket player-prop markets are thin, so their prices move with small orders. "
                      "Track the Prop Log before staking real money, bet only what you can afford to lose, and follow your state's laws."],
    ], columns=["Item", "Detail"])


# ------------------------------------------------------------------ logs
def update_log(existing: pd.DataFrame, pred: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame({
        "game_id": pred.game_id, "logged_at": now, "season": pred.season, "week": pred.week,
        "away": pred.away_team, "home": pred.home_team,
        "pick": np.where(pred.home_win_prob >= 0.5, pred.home_team, pred.away_team),
        "win_pct": r(100 * np.maximum(pred.home_win_prob, 1 - pred.home_win_prob)),
        "model_home_margin": r(pred.pred_margin), "vegas_home_margin": pred.spread_line,
        "model_total": r(pred.pred_total), "vegas_total": pred.total_line,
    })
    log = existing.copy() if not existing.empty else pd.DataFrame(columns=list(new.columns))
    res = games.set_index("game_id")
    played_ids = set(res.index[res.played.astype(bool)])
    # Keep the last pre-game prediction; never overwrite games already played.
    log = pd.concat([log[~log.game_id.isin(new.game_id[~new.game_id.isin(played_ids)])],
                     new[~new.game_id.isin(played_ids)]], ignore_index=True)
    played = log.game_id.isin(played_ids)
    log["actual_home_margin"] = log.game_id.map(res.result).where(played, "")
    log["actual_total"] = log.game_id.map(res.total).where(played, "")
    winner = pd.Series(np.where(res.result > 0, res.home_team, res.away_team), index=res.index)
    log["pick_correct"] = np.where(played, np.where(log.pick == log.game_id.map(winner), "✔", "✘"), "")
    log["season"] = pd.to_numeric(log.season)
    log["week"] = pd.to_numeric(log.week)
    return log.sort_values(["season", "week", "game_id"])


PROP_LOG_COLS = ["season", "week", "logged_at", "player", "stat", "line", "lean", "lean_pct", "projection", "actual", "result"]


def update_prop_log(existing, checker_entries, players_all, week):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    log = existing.copy() if len(existing) else pd.DataFrame(columns=PROP_LOG_COLS)
    if len(checker_entries) and "Lean %" in checker_entries:
        e = checker_entries.copy()
        e = e[(e.Player.astype(str).str.strip() != "") & (e.Line.astype(str).str.strip() != "")]
        lean_pct = pd.to_numeric(e["Lean %"].astype(str).str.rstrip("%"), errors="coerce")
        lean_pct = np.where(lean_pct > 1, lean_pct, lean_pct * 100)
        new = pd.DataFrame({"season": CURRENT_SEASON, "week": week, "logged_at": now, "player": e.Player.str.strip(),
                            "stat": e.Stat.str.strip(), "line": pd.to_numeric(e.Line, errors="coerce"),
                            "lean": e.Lean, "lean_pct": np.round(lean_pct, 1),
                            "projection": pd.to_numeric(e.Projection, errors="coerce").round(1), "actual": "", "result": ""})
        new = new[new.lean.isin(["OVER", "UNDER"])]
        for c in ["season", "week", "line"]:
            log[c] = pd.to_numeric(log[c], errors="coerce")
        key = ["season", "week", "player", "stat", "line"]
        graded = log.result.isin(["HIT", "MISS", "PUSH"])
        keys_new = set(map(tuple, new[key].values))
        keys_graded = set(map(tuple, log.loc[graded, key].values))
        log = pd.concat([log[graded | ~log[key].apply(tuple, axis=1).isin(keys_new)],
                         new[~new[key].apply(tuple, axis=1).isin(keys_graded)]], ignore_index=True)
    if not len(log):
        return pd.DataFrame(columns=PROP_LOG_COLS)
    # Grade anything whose game has been played.
    pa = players_all[players_all.played == True].copy()  # noqa: E712
    pa["name"] = pa.player_display_name.str.lower().str.strip()
    pa = pa.drop_duplicates(["name", "season", "week"]).set_index(["name", "season", "week"])
    actuals, results = [], []
    for row in log.itertuples():
        col = STAT_COLUMNS.get(str(row.stat))
        k = (str(row.player).lower().strip(), int(row.season), int(row.week))
        if row.result in ("HIT", "MISS", "PUSH") or col is None or k not in pa.index:
            actuals.append(row.actual)
            results.append(row.result)
            continue
        a = float(pa.loc[k, col]) if pd.notna(pa.loc[k, col]) else 0.0
        line = float(row.line)
        actuals.append(a)
        results.append("PUSH" if a == line else ("HIT" if (a > line) == (row.lean == "OVER") else "MISS"))
    log["actual"], log["result"] = actuals, results
    return log[PROP_LOG_COLS].sort_values(["season", "week", "player"])


def write_xlsx(tabs, path):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name in [n for n in TAB_ORDER if n in tabs] + [n for n in tabs if n not in TAB_ORDER]:
            df = tabs[name]
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"
            if len(df) and name != CHECKER_TAB:
                ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="013369")
            for i, c in enumerate(df.columns, 1):
                sample = [len(str(v)) for v in df[c].head(200) if not str(v).startswith("=")]
                ws.column_dimensions[get_column_letter(i)].width = min(max([len(str(c))] + sample) + 2, 60)
            if name == CHECKER_TAB:
                for row in ws.iter_rows(min_row=2, min_col=5, max_col=7):
                    for cell in row:
                        cell.number_format = "0.0%"
                for row in ws.iter_rows(min_row=2, max_row=len(df) + 1, min_col=1, max_col=3):
                    for cell in row:
                        cell.fill = PatternFill("solid", fgColor="FFF7CC")
                ws.column_dimensions.group("L", "R", outline_level=1, hidden=False)
            if name == MODELS_TAB:
                for row in ws.iter_rows(min_row=2, max_row=7, min_col=12, max_col=12):
                    for cell in row:
                        cell.number_format = "0.0%"
                        cell.font = Font(color="0000FF")


def report_to_github(text: str):
    """Show a message on the GitHub Actions run summary page (and in the log)."""
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(text + "\n")


def sheets_configured() -> bool:
    return bool(SPREADSHEET_ID and (keyless_available() or GOOGLE_CREDS_JSON))


def gsheet():
    import gspread
    from google.auth.exceptions import GoogleAuthError
    c, email, how = google_credentials(["https://www.googleapis.com/auth/spreadsheets"])
    print(f"Publisher: writing to Google Sheets as {email} via {how}")
    try:
        # BackOffHTTPClient waits and retries automatically if Google says "too many requests".
        return gspread.authorize(c, http_client=gspread.BackOffHTTPClient).open_by_key(SPREADSHEET_ID)
    except (gspread.exceptions.APIError, gspread.exceptions.SpreadsheetNotFound, PermissionError) as e:
        report_to_github(
            "## The bot can't open the NFL Spreadsheet yet\n\n"
            f"Share the sheet with this service account as **Editor**:\n\n`{email}`\n\n"
            "Open the sheet, click Share, paste the address, choose Editor, untick Notify people, and Send. "
            "Also check that the Google Sheets API is enabled in the Google Cloud project and that the "
            "NFL_SPREADSHEET_ID secret is the ID from the sheet's URL. Then re-run this workflow.\n\n"
            f"Google's response: {e}")
        raise SystemExit(1)
    except GoogleAuthError as e:
        fix = ("Check the Workload Identity setup: the GCP_WORKLOAD_IDENTITY_PROVIDER variable must be the provider "
               "name printed by the setup commands, the provider must allow this repository, and the service account "
               "must grant roles/iam.workloadIdentityUser to it. The IAM Service Account Credentials API must be enabled."
               if keyless_available() else
               "The key in the GOOGLE_CREDS_JSON secret was refused (deleted, disabled or incomplete). If your project "
               "blocks key creation, use keyless sign-in instead (see nfl_predictor/README.md).")
        report_to_github(f"## Google rejected the bot's login\n\nAccount: `{email}`.\n\n{fix}\n\nGoogle's response: {e}")
        raise SystemExit(1)


def read_tab(sh, name) -> pd.DataFrame:
    try:
        values = sh.worksheet(name).get_all_values()
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame(values[1:], columns=values[0]) if values else pd.DataFrame()


def write_gsheet(sh, tabs, checker):
    """Write every tab in a handful of batched API calls.

    Google Sheets allows 60 write requests per minute per user. Writing tab by tab took
    about 80 calls, so all clears, values and formatting are batched (about 5 calls in total)."""
    existing = {ws.title: ws for ws in sh.worksheets()}
    to_create = [n for n in list(tabs) + [CHECKER_TAB] if n not in existing]
    if to_create:
        sh.batch_update({"requests": [{"addSheet": {"properties": {"title": n}}} for n in to_create]})
        existing = {ws.title: ws for ws in sh.worksheets()}

    # 1. Clear the bot's tabs (values only; the user's Prop Checker is never cleared).
    sh.values_batch_clear(body={"ranges": [f"'{n}'" for n in tabs]})

    # 2. Grid size, frozen header, header style and filters for every bot tab, in one call.
    requests = []
    for name, df in tabs.items():
        ws = existing[name]
        rows, cols = len(df) + 1, max(len(df.columns), 1)
        props = ws._properties.get("gridProperties", {}) if hasattr(ws, "_properties") else {}
        requests.append({"updateSheetProperties": {  # only ever grow, so existing filters stay valid
            "properties": {"sheetId": ws.id, "gridProperties": {
                "rowCount": max(rows + 1, props.get("rowCount", 0)),
                "columnCount": max(cols, props.get("columnCount", 0)), "frozenRowCount": 1}},
            "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}})
        requests.append({"repeatCell": {"range": grid(ws.id, 0, 1, 0, cols), "cell": {"userEnteredFormat": HEADER_FMT},
                                        "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}})
        # Reset number formats so a column that used to hold dates doesn't show numbers as dates.
        requests.append({"repeatCell": {"range": grid(ws.id, 1, rows + 1, 0, cols), "cell": {"userEnteredFormat": {}},
                                        "fields": "userEnteredFormat.numberFormat"}})
        if len(df) > 1 and name != "Overview":
            requests.append({"setBasicFilter": {"filter": {"range": grid(ws.id, 0, rows, 0, cols)}}})
    if MODELS_TAB in tabs:
        requests.append({"repeatCell": {"range": grid(existing[MODELS_TAB].id, 1, 7, 11, 12), "cell": {"userEnteredFormat": {
            "numberFormat": {"type": "PERCENT", "pattern": "0.0%"},
            "textFormat": {"foregroundColor": {"red": 0, "green": 0, "blue": 1}}}},
            "fields": "userEnteredFormat.numberFormat,userEnteredFormat.textFormat.foregroundColor"}})
    checker_new = CHECKER_TAB in to_create  # created once; afterwards it belongs to the user
    if checker_new:
        cid, n = existing[CHECKER_TAB].id, len(checker) + 1
        requests += [
            {"updateSheetProperties": {"properties": {"sheetId": cid, "gridProperties": {
                "rowCount": n + 5, "columnCount": len(checker.columns), "frozenRowCount": 1}},
                "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}},
            {"repeatCell": {"range": grid(cid, 0, 1, 0, len(checker.columns)), "cell": {"userEnteredFormat": HEADER_FMT},
                            "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
            {"repeatCell": {"range": grid(cid, 1, n, 4, 7), "cell": {"userEnteredFormat": {
                "numberFormat": {"type": "PERCENT", "pattern": "0.0%"}}}, "fields": "userEnteredFormat.numberFormat"}},
            {"repeatCell": {"range": grid(cid, 1, n, 0, 3), "cell": {"userEnteredFormat": {
                "backgroundColor": {"red": 1, "green": 0.97, "blue": 0.8}}}, "fields": "userEnteredFormat.backgroundColor"}},
            {"setDataValidation": {"range": grid(cid, 1, n, 1, 2), "rule": {
                "condition": {"type": "ONE_OF_LIST", "values": [{"userEnteredValue": s} for s in sorted(STAT_COLUMNS)]},
                "showCustomUi": True, "strict": False}}},
            {"addDimensionGroup": {"range": {"sheetId": cid, "dimension": "COLUMNS", "startIndex": 11, "endIndex": 18}}}]
    if "Sheet1" in existing and "Sheet1" not in tabs and len(existing) > 1:
        requests.append({"deleteSheet": {"sheetId": existing.pop("Sheet1").id}})
    order = [n for n in TAB_ORDER if n in existing] + [n for n in existing if n not in TAB_ORDER]
    requests += [{"updateSheetProperties": {"properties": {"sheetId": existing[n].id, "index": i}, "fields": "index"}}
                 for i, n in enumerate(order)]
    sh.batch_update({"requests": requests})

    # 3. All values in one call.
    from sheet_style import blank_repeats
    data = [{"range": f"'{n}'!A1", "values": [list(df.columns)] + clean(blank_repeats(n, df))} for n, df in tabs.items()]
    if checker_new:
        data.append({"range": f"'{CHECKER_TAB}'!A1", "values": [list(checker.columns)] + clean(checker)})
    sh.values_batch_update(body={"valueInputOption": "USER_ENTERED", "data": data})

    # 4. Look and feel (widths, colours, number formats, notes) in one more call.
    import sheet_style as S
    meta = S.sheet_metadata(sh)
    style = []
    for name, df in tabs.items():
        sid = existing[name].id
        style += S.style_requests(sid, name, df, meta.get(sid))
    cid = existing[CHECKER_TAB].id
    style += S.style_requests(cid, CHECKER_TAB, checker, meta.get(cid), user_tab=True)
    try:
        sh.batch_update({"requests": style})
    except Exception as e:  # styling must never stop the data from being saved
        print(f"WARNING: sheet styling failed: {e}")


def build():
    """Build every tab. Returns (tabs owned by the bot, the Prop Checker template)."""
    games = pd.read_csv(PROCESSED / "games.csv")
    tg = pd.read_csv(PROCESSED / "team_games.csv", parse_dates=["kickoff"])
    dvp = pd.read_csv(PROCESSED / "dvp.csv")
    inj = pd.read_csv(PROCESSED / "injuries.csv")
    players_all = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                              usecols=["player_id", "player_display_name", "season", "week", "opponent_team", "played"]
                              + list(STAT_COLUMNS.values()))
    pred = pd.read_csv(OUTPUT / "game_predictions.csv")
    proj = pd.read_csv(OUTPUT / "player_projections.csv", low_memory=False)
    dists = pd.read_csv(OUTPUT / "prop_distributions.csv")
    edges_path = OUTPUT / "polymarket_edges.csv"
    edges = pd.read_csv(edges_path) if edges_path.exists() and edges_path.stat().st_size > 5 else pd.DataFrame()
    report = json.loads((OUTPUT / "model_report.json").read_text())
    manifest_path = PROCESSED.parent / "raw" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    week = report.get("week")

    sh = gsheet() if sheets_configured() else None
    if sh:
        old_log, old_props, entries = read_tab(sh, LOG_TAB), read_tab(sh, PROP_LOG_TAB), read_tab(sh, CHECKER_TAB)
    else:
        old_log = pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame()
        old_props = pd.read_csv(PROP_LOG_CSV, keep_default_na=False) if PROP_LOG_CSV.exists() else pd.DataFrame()
        entries = pd.DataFrame()
    log = update_log(old_log, pred, games)
    prop_log = update_prop_log(old_props, entries, players_all, week)
    log.to_csv(LOG_CSV, index=False)
    prop_log.to_csv(PROP_LOG_CSV, index=False)
    # Kept with the bots' memory too: the learner reads it (before this step) to tune the
    # PrizePicks safety margin from your real Prop Checker results.
    prop_log.to_csv(MEMORY / "prop_log.csv", index=False)

    eligible = eligible_players(proj, inj)
    stat_models = pd.read_csv(OUTPUT / "stat_models.csv")
    learner_state = __import__("bot_learner").state()
    projections = player_tab(eligible, dists, players_all)
    tabs = {
        "Overview": overview_tab(report, manifest, week, prop_log),
        "Suggested Picks": suggested_picks_tab(),
        "Picks Record": picks_record_tab(),
        "Best Bets": best_bets_tab(),
        "Sink or Swim Upsets": upset_tab(),
        "Sink or Swim Players": players_tab(),
        "Learning": learning_tab(),
        "Game Predictions": game_tab(pred, games, inj, edges),
        "Polymarket Edges": edges_tab(edges),
        PROJ_TAB: projections,
        PROP_LOG_TAB: prop_log,
        "Team Power": team_tab(tg),
        "Defense vs Position": dvp_tab(dvp),
        "Injuries": injury_tab(inj),
        "Model Accuracy": accuracy_tab(report),
        "Accuracy by Type": type_tab(),
        "Totals vs Market": totals_tab(),
        "Accuracy by Division": division_tab(),
        MODELS_TAB: models_tab(stat_models, learner_state["decisions"]["pp_margin"]),
        LOG_TAB: log,
    }
    return tabs, checker_tab(projections), sh


def upset_tab():
    """Sink or Swim Upsets: games where the favourite is in danger (a failure leaves a one-line tab, never stops the run)."""
    import upsets
    from core import upset
    return upset.safe(upsets.build, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), label="Sink or Swim Upsets")


def players_tab():
    """Sink or Swim Players: who is likely to finish under his last-6-game average this week."""
    import fades
    from core import upset
    return upset.safe(fades.build, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), label="Sink or Swim Players")


def run():
    tabs, checker, sh = build()
    xlsx = OUTPUT / "NFL_Matchup_Predictor.xlsx"
    write_xlsx({**tabs, CHECKER_TAB: checker}, xlsx)
    print(f"Publisher: wrote {xlsx}")
    if sh:
        write_gsheet(sh, tabs, checker)
        print(f"Publisher: updated Google Sheet {SPREADSHEET_ID}")
    else:
        missing = [n for n, v in [("NFL_SPREADSHEET_ID", SPREADSHEET_ID),
                                  ("Google sign-in (GCP_WORKLOAD_IDENTITY_PROVIDER variable, or GOOGLE_CREDS_JSON)",
                                   keyless_available() or GOOGLE_CREDS_JSON)] if not v]
        msg = f"Google Sheets skipped: missing {', '.join(missing)}. The Excel file was still written."
        if os.environ.get("GITHUB_ACTIONS"):
            report_to_github("## " + msg + "\n\nAdd the missing repository secret under Settings, "
                             "Secrets and variables, Actions, then re-run this workflow.")
        else:
            print("Publisher: " + msg)


if __name__ == "__main__":
    run()
