"""Publisher: run the whole prototype and write data/output/NBA_Prototype.xlsx (5 tabs).

    python collector.py && python compiler.py && python publish.py
"""
import json
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule, FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

import model
import core.market as market
from core.market import best_bets_tab
from core.tz import CT, tip_label

import props
from config import CURRENT_SEASON, MEMORY, OUTPUT, PROCESSED, RAW

ET = ZoneInfo("America/New_York")
NAVY, BAND = "13294B", "F3F5F9"
GREEN, RED, AMBER = "D9F0DC", "FADBDB", "FFF0C7"


def projections_tab(proj, injuries):
    inj = injuries.set_index("player_id").status if len(injuries) else pd.Series(dtype=str)
    d = proj.copy()
    d["Injury Report"] = d.player_id.map(inj).fillna("")
    d = d[d["Injury Report"] != "Out"]
    d["Starter"] = d.starter_last.map({1.0: "Yes", 0.0: "No"}).fillna("")
    d["Rest"] = d.apply(lambda r: "Back-to-back" if r.b2b == 1 else ("" if pd.isna(r.rest_days) else f"{int(r.rest_days)}d"), axis=1)
    d["Returning"] = d.games_missed.map(lambda g: f"missed {int(g)}" if g >= 1 else "")
    names = {"pts": "pts", "reb": "reb", "ast": "ast", "tpm": "threes"}

    def matchup(r):  # how tonight's defence has treated this role, beyond how it treats everyone (at least half a unit, or 0.25 for threes)
        bits = [f"{names[s]} {r[f'mu_{s}']:+.1f}" for s in names if abs(r.get(f"mu_{s}", 0) or 0) >= (0.25 if s == "tpm" else 0.5)]
        return f"{r.opp} vs {r.role}s: " + ", ".join(bits) if bits else ""
    d["Matchup"] = d.apply(matchup, axis=1) if "role" in d else ""
    out = pd.DataFrame({
        "Player": d.player, "Team": d.team, "Opp": d.opp, "Date": d.date, "Home": d.home.map({1: "Home", 0: "Away"}),
        "Starter": d.Starter, "Min (recent)": d.form_min.round(1), "Rest": d.Rest, "Returning": d.Returning,
        "Injury Report": d["Injury Report"],
        # learned from graded lines (core.injury): how much a listed player's points projection was moved; already applied
        "Injury impact %": ((d.inj_factor_pts - 1) * 100).round(1).where(lambda x: x != 0) if "inj_factor_pts" in d else None,
        "Matchup": d.Matchup,
        "Points": d.pts.round(1), "Pts 10th": d.pts_p10.round(1), "Pts 90th": d.pts_p90.round(1),
        "Rebounds": d.reb.round(1), "Assists": d.ast.round(1), "3-PT Made": d.tpm.round(1),
        "Steals": d.stl.round(1), "Blocks": d.blk.round(1), "Turnovers": d.tov.round(1),
        "Pts+Rebs+Asts": d.pra.round(1), "PRA 10th": d.pra_p10.round(1), "PRA 90th": d.pra_p90.round(1),
        "Pts+Rebs": d.pr.round(1), "Pts+Asts": d.pa.round(1), "Rebs+Asts": d.ra.round(1),
    })
    tip = {g["game_id"]: g["start_utc"] for g in json.loads((RAW / "upcoming.json").read_text())}
    out["Tip (CT)"] = [tip_label(tip.get(str(g))) for g in d.game_id]
    out["_tip"] = [tip.get(str(g), "") for g in d.game_id]
    out = out.sort_values(["_tip", "Team", "Min (recent)"], ascending=[True, True, False]).drop(columns="_tip")  # games in start order
    return out.reset_index(drop=True)


def games_tab():
    up = json.loads((RAW / "upcoming.json").read_text())
    rows = []
    for g in sorted(up, key=lambda g: g["start_utc"]):
        t = list(g["teams"].values())
        away, home = next(x for x in t if not x["home"]), next(x for x in t if x["home"])
        rows.append({"Date": g["date"], "Away": away["abbr"], "Home": home["abbr"],
                     "DraftKings Line": g.get("details") or "not posted yet", "Total": g.get("total")})
    return pd.DataFrame(rows)


def overview_tab(bt):
    model_stats = bt[bt.source == "model"]
    rows = [
        ["Sheet", f"NBA prototype · built {datetime.now(CT):%Y-%m-%d %H:%M} CT · season {CURRENT_SEASON - 1}-{str(CURRENT_SEASON)[2:]}"],
        ["What it is", "A first NBA version of the NFL bots: it collects every finished game (ESPN box scores, 3 seasons), builds "
                       "each player's point-in-time form, rest and game context, projects the next few days of games, and "
                       "compares the projections with live Polymarket player-prop prices."],
        ["", ""],
        ["Projection method", "Per stat, the best of four learners (XGBoost, random forest, gradient boosting, or all three averaged, chosen on the earlier season) on recent form (minutes, points, rebounds, assists, threes...), "
                              "rest days, back-to-backs, games missed, DraftKings spread and total, team and opponent scoring form. "
                              "A stat uses the model only if it clearly beat a plain recent average on the earlier season."],
        ["Back-test (held-out 2026-27 games)", f"The model is used for {len(model_stats)} of {len(bt)} stats and cuts average error by "
                                               f"{model_stats.gain_pct.min():.1f}-{model_stats.gain_pct.max():.1f}% vs a recent average "
                                               "(best: Pts+Rebs+Asts). For the rest the recent average is already as good. See Backtest."],
        ["Teammates out", f"The recent production of a team's absent regulars (points, assists, rebounds, minutes, shots) is a model input, "
                          f"because their usage moves to the players who stay. It improved projections by {bt.teammate_gain_pct.mean():.1f}% on average "
                          f"(Points {bt[bt.stat == 'Points'].teammate_gain_pct.iloc[0]:.1f}%, Assists {bt[bt.stat == 'Assists'].teammate_gain_pct.iloc[0]:.1f}%) and is the "
                          "biggest single gain after recent form. Past games use who actually played; upcoming games use the injury report (Out)."],
        ["Same-opponent history", f"Each player's average over his last 5 games against tonight's opponent (and its gap from his current form) is a model input. "
                                  f"Back-test effect: {bt.opp_history_gain_pct.mean():+.2f}% on average (range {bt.opp_history_gain_pct.min():+.2f}% to {bt.opp_history_gain_pct.max():+.2f}%), "
                                  "i.e. no real signal: five-game samples against one team are mostly noise once recent form is known. Kept as context, not relied on."],
        ["Rest as a factor", f"Adding rest days, back-to-backs and games missed improved projections by only {bt.rest_gain_pct.mean():.2f}% on average: "
                             "once recent minutes are known, rest adds almost nothing in the NBA. It stays in as context, and the "
                             "Player Projections tab shows each player's rest."],
        ["", ""],
        ["Likely Overs", "Overs the bot expects to hit (anchored chance 60%+), in the order the games start; 'Good price?' says whether an edge is left after the price. Rebounds, "
                         "assists, threes, steals, turnovers and Stocks overs at lines below the projection held up in the back-test; Points "
                         "overs rarely reach 60% because a scorer's night varies by about 6 points."],
        ["Calibration", "Over chances are passed through a symmetric calibration fitted on last season's ladders of lines (Under is 1 - Over, so "
                        "no side is favoured); it only nudges chances (never rewrites them) and tightened held-out Brier scores slightly. On held-out games the model slightly OVER-rates "
                        "overs near an even line (points, rebounds, assists), so those are treated cautiously."],
        ["Props order", "Props and projections are listed in the order the games start, best anchored edge first within each tip time."],
        ["Player Projections", "Every rotation player in the next 3 days of games: projected line for each stat, "
                               "10th-90th percentile ranges for points and Pts+Rebs+Asts, rest, back-to-back, injury report."],
        ["Props vs Polymarket", "Each live Polymarket prop (points, rebounds, assists, threes, steals, blocks) with the bot's chance, the price and "
                                "the edge (before fees), best first. Edges over 8 points are flagged: they are usually model error."],
        ["Games", "Upcoming games with the DraftKings line. (No team-level model yet.)"],
        ["Backtest", "Accuracy by stat on games the model never saw, the model vs a recent average, what rest and teammate absences add, and calibration."],
        ["", ""],
        ["Picker", "Builds PrizePicks-style slips (2-6 legs, Power and Flex) from your Lines Inbox, or from the live Polymarket lines if "
                   "it is empty, grades their risk (Green/Yellow/Red) and plays them in simulated PrizePicks, Underdog and Polymarket "
                   "accounts. See Picker Slips, Picker Account and Picker Legs."],
        ["Model Comparison", "Held-out error of each learner per stat, plus the Monte Carlo test: each player-game is simulated 2,000+ times with "
                             "stats tied together by their real correlation, and combos (Pts+Rebs+Asts etc.) use the simulated sum, the direct "
                             "distribution, or their average, whichever scored best (Brier, lower is better)."],
        ["Prop Accuracy", "The learner: every live Polymarket line is logged with the bot's chance before the game and graded from the "
                          "box score afterwards. Starts empty and fills in as games finish."],
        ["Not built yet", "A team model for spreads and totals, and live adaptation of edge thresholds from the graded log."],
        ["Important", "Back-test hit rates use proxy lines built from player averages; real lines are sharper, so expect lower. "
                      "Check injuries and lineups before staking anything, and only bet what you can afford to lose."],
    ]
    return pd.DataFrame(rows, columns=["Item", "Detail"])


def backtest_tab(bt):
    return pd.DataFrame({
        "Stat": bt.stat, "Used": bt.source, "Learner": bt.method, "Games": bt.games, "Avg Miss (model)": bt.mae_model.round(2),
        "Avg Miss (recent avg)": bt.mae_recent_average.round(2), "Better by %": bt.gain_pct.round(1),
        "Inside 80% Range": (100 * bt.inside_80pct_range).round(0), "Rest Features Added %": bt.rest_gain_pct.round(2), "Teammates-Out Added %": bt.teammate_gain_pct.round(2), "Same-Opponent History Added %": bt.opp_history_gain_pct.round(2),
        "Style Matchup Added %": bt.matchup_gain_pct.round(2) if "matchup_gain_pct" in bt else None,
        "Style Matchup Used": bt.matchup_used.map({True: "Yes", False: "No"}) if "matchup_used" in bt else None,
        "Confident Picks (58%+)": bt.confident_picks, "Confident Hit Rate %": (100 * bt.confident_hit_rate).round(1),
    })


def models_tab(bt, mc):
    """Every learner's error on the held-out season, side by side, and how the Monte Carlo sum compares."""
    out = pd.DataFrame({"Stat": bt.stat, "Best Learner": bt.method, "XGBoost Miss": bt.mae_xgb.round(3),
                        "Random Forest Miss": bt.mae_rf.round(3), "Gradient Boost Miss": bt.mae_hgb.round(3),
                        "All Three Averaged Miss": bt.mae_ensemble.round(3),
                        "Recent Average Miss": bt.mae_recent_average.round(3)})
    mc = mc.rename(columns={"Used": "Chance Method"})
    return out.merge(mc.drop(columns=["Coin-flip Brier"]), on="Stat", how="left").fillna({"Chance Method": "direct"})


def style(ws, df, widths=None, wrap=()):
    hdr_font, hdr_fill = Font(bold=True, color="FFFFFF", size=10), PatternFill("solid", fgColor=NAVY)
    for c in ws[1]:
        c.font, c.fill, c.alignment = hdr_font, hdr_fill, Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "B2" if len(df.columns) > 3 else "A2"
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    for i, col in enumerate(df.columns, 1):
        vals = df[col].astype(str)
        w = widths.get(col) if widths and col in widths else min(max(len(col) * 0.9, vals.str.max().__len__() if False else vals.str.len().max() * 1.1 if len(vals) else 8, 8), 60)
        ws.column_dimensions[get_column_letter(i)].width = w
    for r in range(2, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(r, c)
            cell.font = Font(size=10)
            cell.alignment = Alignment(vertical="center", wrap_text=df.columns[c - 1] in wrap)
            if r % 2 == 1:
                cell.fill = PatternFill("solid", fgColor=BAND)
    ws.auto_filter.ref = ws.dimensions


def build_tabs():
    """The five analysis tabs as DataFrames, plus the projections and per-stat distributions behind them."""
    p = model.load()
    bt = pd.read_csv(PROCESSED / "backtest.csv")
    mc = pd.read_csv(PROCESSED / "mc_backtest.csv")
    dists = pickle.load(open(PROCESSED / "dists.pkl", "rb"))
    proj = model.project(p, dists)
    injuries = pd.DataFrame(json.loads((RAW / "injuries.json").read_text()))
    from core import injury
    proj = model.apply_injuries(proj, dists, injuries, injury.load(MEMORY / "injury_effect.json"))
    proj.to_csv(OUTPUT / "projections.csv", index=False)
    edges = props.edges(proj, dists, injuries)
    best = best_bets_tab(edges, lambda e: e.Player + " " + e.Stat + " " + e.Side + " " + e.Line.map("{:g}".format)
                         + " (" + e.Team + " v " + e.Opp + ")", 500, market.rule_note())
    tabs = {"Overview": overview_tab(bt), "Best Bets": best, "Props vs Polymarket": edges.drop(columns="tip_utc") if len(edges) else edges,
            "Likely Overs": props.likely_overs(edges),
            "Player Projections": projections_tab(proj, injuries), "Games": games_tab(), "Backtest": backtest_tab(bt),
            "Model Comparison": models_tab(bt, mc)}
    if tabs["Props vs Polymarket"].empty:
        tabs["Props vs Polymarket"] = pd.DataFrame({"Note": ["No live Polymarket prop prices matched an upcoming game right now."]})
    return tabs, proj, dists, injuries


def main():
    tabs = build_tabs()[0]
    path = OUTPUT / "NBA_Prototype.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tabs.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for name, df in tabs.items():
            ws = xw.sheets[name]
            if name == "Overview":
                style(ws, df, widths={"Item": 30, "Detail": 120}, wrap=("Detail",))
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, 1).font = Font(bold=True, size=10, color=NAVY)
                    ws.cell(r, 2).alignment = Alignment(wrap_text=True, vertical="top")
                    ws.cell(r, 1).alignment = Alignment(vertical="top")
                ws.auto_filter.ref = None
                continue
            style(ws, df, wrap=("Note",))
            cols = list(df.columns)
            if "Edge (pts)" in cols:
                L = get_column_letter(cols.index("Edge (pts)") + 1)
                ws.conditional_formatting.add(f"{L}2:{L}{ws.max_row}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                                                      end_type="num", end_value=8, end_color="8FD19E"))
                if "Side" in cols:  # not every tab with an edge has a side (Likely Overs is all Overs)
                    S = get_column_letter(cols.index("Side") + 1)
                    ws.conditional_formatting.add(f"{S}2:{S}{ws.max_row}", FormulaRule(formula=[f'{S}2="Over"'], font=Font(bold=True, color="1E7B34")))
                    ws.conditional_formatting.add(f"{S}2:{S}{ws.max_row}", FormulaRule(formula=[f'{S}2="Under"'], font=Font(bold=True, color="21579C")))
            if "Injury Report" in cols:
                I = get_column_letter(cols.index("Injury Report") + 1)
                for word, fill in (("Day-To-Day", AMBER), ("Questionable", AMBER), ("Doubtful", RED), ("Out", RED)):
                    ws.conditional_formatting.add(f"{I}2:{I}{ws.max_row}", FormulaRule(formula=[f'{I}2="{word}"'], fill=PatternFill("solid", bgColor=fill)))
            if "Better by %" in cols:
                B = get_column_letter(cols.index("Better by %") + 1)
                ws.conditional_formatting.add(f"{B}2:{B}{ws.max_row}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                                                     end_type="num", end_value=4, end_color="8FD19E"))
    print(f"Publisher: wrote {path} ({', '.join(f'{k} {len(v)}' for k, v in tabs.items())})")


if __name__ == "__main__":
    main()
