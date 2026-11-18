"""Publisher — lays the compiled data and predictions out as spreadsheet tabs.

Always writes data/output/NFL_Matchup_Predictor.xlsx. If NFL_SPREADSHEET_ID and
GOOGLE_CREDS_JSON are set, the same tabs are pushed to that Google Sheet.

The Prediction Log tab keeps every game prediction across runs and grades it
once the result is in, so the model's real track record builds up over time.
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, GOOGLE_CREDS_JSON, OUTPUT, PROCESSED, SEASONS, SPREADSHEET_ID

LOG_TAB = "Prediction Log"
LOG_CSV = OUTPUT / "prediction_log.csv"


def r(x, n=1):
    return x.round(n) if hasattr(x, "round") else round(x, n)


def first_unplayed(df, key):
    """Each team's next-game row, which carries its up-to-date rolling form."""
    return df[(~df.played) & (df.season == CURRENT_SEASON)].sort_values("kickoff").groupby(key).head(1)


# ----------------------------------------------------------------- tabs
def head_to_head(games, a, b):
    m = games[games.played & (((games.home_team == a) & (games.away_team == b)) | ((games.home_team == b) & (games.away_team == a)))]
    if m.empty:
        return "No meetings"
    wins_a = int(((m.home_team == a) & (m.result > 0)).sum() + ((m.away_team == a) & (m.result < 0)).sum())
    return f"{a} {wins_a}-{len(m) - wins_a} ({len(m)} games since {min(SEASONS)})"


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


def game_tab(pred, games, inj):
    week = int(pred.week.min())
    out_list = injury_counts(inj, week)
    t = pd.DataFrame({
        "Week": pred.week, "Date": pred.gameday, "Away": pred.away_team, "Home": pred.home_team,
        "Pick": np.where(pred.pred_margin > 0, pred.home_team, pred.away_team),
        "Win %": r(100 * np.maximum(pred.home_win_prob, 1 - pred.home_win_prob)),
        "Pred Score": [f"{a} {x:.0f} – {h} {y:.0f}" for a, x, h, y in zip(pred.away_team, pred.pred_away_score, pred.home_team, pred.pred_home_score)],
        "Model Spread (home)": r(-pred.pred_margin), "Vegas Spread (home)": -pred.spread_line,
        "Spread Edge (+ = home)": r(pred.pred_margin - pred.spread_line),
        "Model Total": r(pred.pred_total), "Vegas Total": pred.total_line,
        "Total Edge (+ = over)": r(pred.pred_total - pred.total_line),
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


def player_tab(proj, players_all, inj):
    week = int(proj.week.min())
    rep = latest_report(inj, week).dropna(subset=["report_status"]).drop_duplicates("gsis_id").set_index("gsis_id")
    proj = proj.assign(status=proj.player_id.map(rep.label).fillna(""),
                       out_now=proj.player_id.map((rep.week == week) & (rep.report_status == "Out")).fillna(False).astype(bool))
    proj = proj[~proj.out_now]
    # Keep real contributors: each team's main passer and skill players with meaningful usage.
    main_qb = proj[proj.position == "QB"].sort_values("form_attempts").groupby("team").tail(1).index
    keep = proj.index.isin(main_qb) | ((proj.position != "QB") & (proj.form_fantasy_points_ppr >= 4))
    proj = proj[keep]
    vs = (players_all[players_all.played == True]  # noqa: E712
          .groupby(["player_id", "opponent_team"]).fantasy_points_ppr.agg(["mean", "size"]))
    hist = [f"{vs.loc[(pid, o), 'mean']:.1f} ({int(vs.loc[(pid, o), 'size'])} g)" if (pid, o) in vs.index else ""
            for pid, o in zip(proj.player_id, proj.opponent_team)]

    def col(name, n=1):
        return r(proj[name], n) if name in proj else np.nan

    t = pd.DataFrame({
        "Player": proj.player_display_name, "Pos": proj.position, "Team": proj.team, "Opp": proj.opponent_team,
        "Home": np.where(proj.is_home == 1, "Home", "Away"), "Status": proj.status,
        "Proj PPR": col("proj_fantasy_points_ppr"), "Floor (p10)": col("proj_fp_p10"), "Ceiling (p90)": col("proj_fp_p90"),
        "Anytime TD %": r(100 * proj.anytime_td_prob, 0),
        "Pass Yds": col("proj_passing_yards", 0), "Pass TD": col("proj_passing_tds", 2), "INT": col("proj_passing_interceptions", 2),
        "Comp": col("proj_completions"), "Carries": col("proj_carries"), "Rush Yds": col("proj_rushing_yards", 0),
        "Targets": col("proj_targets"), "Rec": col("proj_receptions"), "Rec Yds": col("proj_receiving_yards", 0),
        "Rush+Rec TD": col("proj_total_tds", 2),
        "Recent PPR (wtd)": r(proj.form_fantasy_points_ppr), "Last 3 PPR": r(proj.last3_fp),
        "Target Share %": r(100 * proj.form_target_share), "Carry Share %": r(100 * proj.form_carry_share),
        "Opp PPR Allowed vs Pos": r(proj.dvp_fantasy_points_ppr), "Opp vs League Avg": r(proj.dvp_fp_vs_avg),
        "Team Implied Pts": r(proj.vegas_implied), "Avg PPR vs This Opp": hist,
    })
    return t.sort_values("Proj PPR", ascending=False)


def team_tab(tg):
    snap = first_unplayed(tg, "team").set_index("team")
    cur = tg[(tg.season == CURRENT_SEASON) & tg.played]
    rec = cur.groupby("team").agg(W=("win", lambda s: int((s == 1).sum())), L=("win", lambda s: int((s == 0).sum())),
                                  PF=("points_for", "mean"), PA=("points_against", "mean"))
    elo = pd.read_csv(PROCESSED / "elo_current.csv", index_col="team").elo
    t = rec.join(snap[["form_off_epa_play", "form_def_epa_play", "form_points_for", "form_points_against",
                       "form_turnovers", "form_takeaways"]]).join(elo)
    t = t.reset_index()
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
        t[f"{pos} Rank"] = wide[pos].rank(ascending=True).astype("Int64").values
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
    rows = []
    t = report["team"]
    rows.append(["Games: margin MAE (pts)", t["result"]["holdout_mae"], t["result"]["vegas_mae"], "Vegas spread", t.get("holdout_games")])
    rows.append(["Games: total MAE (pts)", t["total"]["holdout_mae"], t["total"]["vegas_mae"], "Vegas total", t.get("holdout_games")])
    rows.append(["Games: winner accuracy", t.get("winner_accuracy"), t.get("vegas_winner_accuracy"), "Vegas favorite", t.get("holdout_games")])
    for k, v in report["players"].items():
        rows.append([f"Players: {k}", v["holdout_mae"], v["baseline_mae"],
                     "base rate" if "Brier" in k else "recent-form avg", v["rows"]])
    df = pd.DataFrame(rows, columns=["Metric", "Model", "Benchmark", "Benchmark Is", "Games/Rows Tested"])
    df[["Model", "Benchmark"]] = df[["Model", "Benchmark"]].astype(float).round(3)
    return df


def overview_tab(report, manifest, week):
    t = report["team"]
    return pd.DataFrame([
        ["Last updated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")],
        ["Data collected (UTC)", manifest.get("collected_at", "")[:16].replace("T", " ")],
        ["Seasons in data", f"{min(SEASONS)}–{max(SEASONS)}"],
        ["Predicting", f"{CURRENT_SEASON} Week {week}"],
        ["Data source", "nflverse (play-by-play derived stats, schedules, Vegas lines, weather, injury reports)"],
        ["Game model", f"margin: {t['result']['model']}, total: {t['total']['model']} (chosen by holdout error)"],
        ["Holdout winner accuracy", f"{100 * (t.get('winner_accuracy') or 0):.1f}% (Vegas favorite: {100 * (t.get('vegas_winner_accuracy') or 0):.1f}%)"],
        ["", ""],
        ["Tabs", ""],
        ["Game Predictions", "Pick, win %, predicted score, model vs Vegas spread/total (Edge = model minus Vegas, home view), form, weather, head-to-head, key injuries"],
        ["Player Projections", "Stat projections with floor/ceiling range, anytime TD %, usage, opponent defense vs position, history vs opponent"],
        ["Team Power", "Elo power ranking, record, efficiency ranks (EPA/play), recent scoring and turnovers"],
        ["Defense vs Position", "PPR points each defense has recently allowed to QB/RB/WR/TE (rank 1 = toughest)"],
        ["Injuries", "Latest official injury report per team"],
        ["Model Accuracy", "How the models scored on this season's games they were not trained on, vs a benchmark"],
        ["Prediction Log", "Every game prediction made, graded automatically once the result is final"],
        ["", ""],
        ["Note", "Projections are statistical estimates, not guarantees. Big 'Edge' values mean the model disagrees with Vegas — the market is usually right."],
    ], columns=["Item", "Detail"])


def update_log(existing: pd.DataFrame, pred: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame({
        "game_id": pred.game_id, "logged_at": now, "season": pred.season, "week": pred.week,
        "away": pred.away_team, "home": pred.home_team,
        "pick": np.where(pred.pred_margin > 0, pred.home_team, pred.away_team),
        "win_pct": r(100 * np.maximum(pred.home_win_prob, 1 - pred.home_win_prob)),
        "model_home_margin": r(pred.pred_margin), "vegas_home_margin": pred.spread_line,
        "model_total": r(pred.pred_total), "vegas_total": pred.total_line,
    })
    log = existing.copy() if not existing.empty else pd.DataFrame(columns=list(new.columns))
    # Replace not-yet-played predictions with the latest pre-game version.
    log = pd.concat([log[~log.game_id.isin(new.game_id)], new], ignore_index=True)
    res = games.set_index("game_id")
    played = log.game_id.map(res.played).fillna(False).astype(bool)
    log["actual_home_margin"] = log.game_id.map(res.result).where(played, "")
    log["actual_total"] = log.game_id.map(res.total).where(played, "")
    winner = np.where(res.result > 0, res.index.map(res.home_team), res.index.map(res.away_team))
    winner = pd.Series(winner, index=res.index)
    log["pick_correct"] = np.where(played, np.where(log.pick == log.game_id.map(winner), "✔", "✘"), "")
    m = pd.to_numeric(log.model_home_margin, errors="coerce")
    v = pd.to_numeric(log.vegas_home_margin, errors="coerce")
    a = pd.to_numeric(log.actual_home_margin, errors="coerce")
    beat = (m - a).abs() < (v - a).abs()
    log["closer_than_vegas"] = np.where(played & v.notna(), np.where(beat, "✔", "✘"), "")
    return log.sort_values(["season", "week", "game_id"])


# ----------------------------------------------------------- writers
def clean(df) -> list[list]:
    """Plain Python values (no NaN / numpy types) so the Sheets API accepts them."""
    def cell(v):
        if v is None or v is pd.NA or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        return v.item() if isinstance(v, np.generic) else v
    return [[cell(v) for v in row] for row in df.astype(object).values.tolist()]


def write_xlsx(tabs, path):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tabs.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"
            if len(df):
                ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="013369")
            for i, c in enumerate(df.columns, 1):
                width = max([len(str(c))] + [len(str(v)) for v in df[c].head(200)]) + 2
                ws.column_dimensions[get_column_letter(i)].width = min(width, 60)


def gsheet_client():
    import gspread
    from google.oauth2.service_account import Credentials
    creds = json.loads(GOOGLE_CREDS_JSON)
    if "private_key" in creds:
        creds["private_key"] = creds["private_key"].replace("\\n", "\n")
    c = Credentials.from_service_account_info(creds, scopes=["https://www.googleapis.com/auth/spreadsheets"])
    return gspread.authorize(c).open_by_key(SPREADSHEET_ID)


def read_log_from_sheet(sh) -> pd.DataFrame:
    try:
        return pd.DataFrame(sh.worksheet(LOG_TAB).get_all_records())
    except Exception:
        return pd.DataFrame()


def write_gsheet(sh, tabs):
    existing = {ws.title: ws for ws in sh.worksheets()}
    for name, df in tabs.items():
        values = [list(df.columns)] + clean(df)
        ws = existing.get(name) or sh.add_worksheet(title=name, rows=max(len(values) + 10, 50), cols=max(len(df.columns), 5))
        ws.clear()
        ws.resize(rows=max(len(values), 2), cols=max(len(df.columns), 2))
        ws.update(values, "A1", value_input_option="USER_ENTERED")
        ws.freeze(rows=1)
        ws.format("1:1", {"textFormat": {"bold": True, "foregroundColor": {"red": 1, "green": 1, "blue": 1}},
                          "backgroundColor": {"red": 0.0, "green": 0.2, "blue": 0.41}})
    # Drop the default empty "Sheet1" once our tabs exist.
    if "Sheet1" in existing and "Sheet1" not in tabs and len(sh.worksheets()) > 1:
        sh.del_worksheet(existing["Sheet1"])


def run():
    games = pd.read_csv(PROCESSED / "games.csv")
    tg = pd.read_csv(PROCESSED / "team_games.csv", parse_dates=["kickoff"])
    dvp = pd.read_csv(PROCESSED / "dvp.csv")
    inj = pd.read_csv(PROCESSED / "injuries.csv")
    players_all = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False, usecols=["player_id", "opponent_team", "played", "fantasy_points_ppr"])
    pred = pd.read_csv(OUTPUT / "game_predictions.csv")
    proj = pd.read_csv(OUTPUT / "player_projections.csv", low_memory=False)
    report = json.loads((OUTPUT / "model_report.json").read_text())
    manifest_path = PROCESSED.parent / "raw" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    sh = gsheet_client() if SPREADSHEET_ID and GOOGLE_CREDS_JSON else None
    existing_log = read_log_from_sheet(sh) if sh else (pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame())
    log = update_log(existing_log, pred, games)
    log.to_csv(LOG_CSV, index=False)

    tabs = {
        "Overview": overview_tab(report, manifest, report.get("week")),
        "Game Predictions": game_tab(pred, games, inj),
        "Player Projections": player_tab(proj, players_all, inj),
        "Team Power": team_tab(tg),
        "Defense vs Position": dvp_tab(dvp),
        "Injuries": injury_tab(inj),
        "Model Accuracy": accuracy_tab(report),
        LOG_TAB: log,
    }
    xlsx = OUTPUT / "NFL_Matchup_Predictor.xlsx"
    write_xlsx(tabs, xlsx)
    print(f"Publisher: wrote {xlsx}")
    if sh:
        write_gsheet(sh, tabs)
        print(f"Publisher: updated Google Sheet {SPREADSHEET_ID}")
    else:
        print("Publisher: NFL_SPREADSHEET_ID / GOOGLE_CREDS_JSON not set — skipped Google Sheets")


if __name__ == "__main__":
    run()
