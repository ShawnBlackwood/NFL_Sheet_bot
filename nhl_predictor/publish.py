"""Builds every analysis tab as a DataFrame (the live bot writes them to the Google Sheet and as CSVs)."""
import json
import pickle
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import games
import markets
import model
from core.tz import CT, tip_label
import core.market as market
from core.market import best_bets_tab
import odds
from config import GOALIE_STATS, OUTPUT, PROCESSED, RAW, STATS
from sim import Chances

ET = ZoneInfo("America/New_York")
HORIZON_DAYS = 3


def line_for(mu):
    return np.floor(np.asarray(mu, float)) + 0.5


def overview_tab(bt, mc, team):
    t = team.iloc[0]
    used = bt[bt.source == "model"]
    rows = [
        ["Sheet", f"NHL · built {datetime.now(CT):%Y-%m-%d %H:%M} CT · regular season, all 32 teams"],
        ["What it is", "A third sport on the same engine as the NFL and NBA sheets: every finished game's box score from the league's "
                       "public API (3 seasons), point-in-time form and rest for every player and team, projections for the next "
                       "3 days, a team model that prices Polymarket moneylines and totals, and the simulated slip accounts."],
        ["", ""],
        ["Team model", f"Expected goals for each side (gradient boosting + XGBoost, Poisson loss) → win chance, total goals and spread by exact "
                       f"Poisson maths. On {int(t.games)} held-out 2026-27 games it picked {t.winner_right_pct:.1f}% of winners (always picking the home team: "
                       f"{t.home_team_always_pct:.1f}%), Brier {t.brier_bot:.4f} vs {t.brier_home_rate:.4f} for the home-win rate, total-goals error "
                       f"{t.total_mae_bot:.2f} vs {t.total_mae_league_avg:.2f}. Real but small: hockey is a low-scoring, high-luck sport."],
        ["Player model", f"Per stat, the best of four learners (gradient boosting, random forest, XGBoost, their average; chosen on the earlier season). "
                         f"It beats a plain recent average on {len(used)} of {len(bt)} stats ({', '.join(used.stat)}); for the rest the recent average is "
                         "already as good, so that is what is used. Goalie saves is the clearest gain."],
        ["Monte Carlo", "Points are goals + assists, so each skater's game is simulated 2,000+ times with stats tied by their real correlation. "
                        f"Back-test verdict for Points: {mc.iloc[0]['Used']}."],
        ["No injury feed", "The league publishes no injury report, so upcoming lineups are the players who played in the last 5 games, and a "
                           "goalie is the team's last starter. Check lineups and the confirmed starting goalie before using any number."],
        ["", ""],
        ["Games vs Polymarket", "Every Polymarket NHL moneyline and total with the bot's chance, the price and the edge (before fees), best first. "
                                "Edges over 8 points are flagged: they are usually model error. Polymarket lists no NHL player props."],
        ["Book Lines", "Player prop lines from DraftKings, FanDuel, BetMGM, Caesars and others plus the PrizePicks and Underdog boards "
                       "(via The Odds API, needs a key): every line with the bot's chance, the best side and the edge against each book's "
                       "no-vig price (pick'em boards: against the 54.2% Flex break-even). Compare a line across books to shop for the best number."],
        ["Prop Ladders", "The chance each skater reaches 1+, 2+, 3+ ... of shots, points, goals, assists, hits and blocks, and each "
                         "goalie reaches 20+/25+/30+/35+ saves: the format most NHL props are posted in (anytime goal = Goals 1+)."],
        ["Game Predictions", "Every game in the next 3 days: win chance, expected goals for each side, expected total, back-to-backs."],
        ["Player Projections", "Skaters and likely starting goalies for those games: projection and the chance of going over the nearest .5 line, per stat."],
        ["Picker", "Builds PrizePicks-style slips from lines you paste into the Lines Inbox (there is no public NHL prop feed), grades risk "
                   "(Green/Yellow/Red) and plays them in simulated PrizePicks, Underdog and Polymarket accounts."],
        ["Prop Accuracy", "The learner: every projection is logged at its nearest .5 line before the game, every game with the bot's win chance and "
                          "Polymarket's price, then graded from the box score. Starts empty and fills in as games finish."],
        ["Important", "Back-test hit rates use proxy lines built from player averages; real lines are sharper, so expect lower. Only bet what you can afford to lose."],
    ]
    return pd.DataFrame(rows, columns=["Item", "Detail"])


def backtest_tab(bt):
    return pd.DataFrame({"Stat": bt.stat, "Used": bt.source, "Learner": bt.method, "Games": bt.games,
                         "Avg Miss (model)": bt.mae_model.round(3), "Avg Miss (recent avg)": bt.mae_recent_average.round(3),
                         "Better by %": bt.gain_pct.round(1), "Inside 80% Range": (100 * bt.inside_80pct_range).round(0),
                         "Style Matchup Added %": bt.matchup_gain_pct.round(2) if "matchup_gain_pct" in bt else None,
                         "Style Matchup Used": bt.matchup_used.map({True: "Yes", False: "No"}) if "matchup_used" in bt else None,
                         "Confident Picks (58%+)": bt.confident_picks, "Confident Hit Rate %": (100 * bt.confident_hit_rate).round(1)})


def models_tab(bt, mc):
    out = pd.DataFrame({"Stat": bt.stat, "Best Learner": bt.method, "XGBoost Miss": bt.mae_xgb.round(3),
                        "Random Forest Miss": bt.mae_rf.round(3), "Gradient Boost Miss": bt.mae_hgb.round(3),
                        "All Three Averaged Miss": bt.mae_ensemble.round(3), "Recent Average Miss": bt.mae_recent_average.round(3)})
    mc = mc.rename(columns={"Used": "Chance Method"}).drop(columns=["Coin-flip Brier"])
    return out.merge(mc, on="Stat", how="left").fillna({"Chance Method": "direct"})


def game_predictions_tab(pred):
    if pred.empty:
        return pd.DataFrame({"Note": ["No upcoming games in the next few days."]})
    tip = {g["game_id"]: g["start_utc"] for g in json.loads((RAW / "upcoming.json").read_text())}
    p = pred.assign(_tip=pred.game_id.astype(str).map(tip), _label=pred.game_id.astype(str).map(upcoming_tips())).sort_values(["_tip", "game_id"])
    return pd.DataFrame({"Date": p.date, "Tip-off (CT)": [tip_label(t) for t in p._tip], "Away": p.away, "Home": p.home, "Home Win %": (100 * p.p_home).round(1),
                         "Away Win %": (100 * (1 - p.p_home)).round(1), "Exp Goals Home": p.lam_home.round(2),
                         "Exp Goals Away": p.lam_away.round(2), "Exp Total": p.exp_total.round(2),
                         "Home B2B": p.b2b_h.map({1.0: "Yes", 0.0: ""}).fillna(""), "Away B2B": p.b2b_a.map({1.0: "Yes", 0.0: ""}).fillna("")})


def projections_tab(proj, dists):
    ch = Chances(proj, dists)
    cols = {"Player": proj.name, "Team": proj.team, "Opp": proj.opp, "Date": proj.date, "Home": proj.home.map({1: "Home", 0: "Away"}),
            "Pos": proj.pos, "TOI (recent)": proj.form_toi.round(1), "Rest": np.where(proj.b2b == 1, "Back-to-back", ""),
            "Injury": proj.injury if "injury" in proj else ""}
    names = {"sog": "shots", "pts": "pts", "goals": "goals", "ast": "ast", "hits": "hits", "blk": "blocks"}
    cut = {"sog": 0.3, "hits": 0.3, "blk": 0.3}

    def matchup(r):  # how tonight's opponent has treated this role vs those players' own norms (shown when the effect is notable)
        bits = [f"{names[s]} {r[f'mu_{s}']:+.2f}" for s in names if abs(r.get(f"mu_{s}", 0) or 0) >= cut.get(s, 0.08)]
        return f"{r.opp} vs {r.role}s: " + ", ".join(bits) if bits and r.get("role") not in (None, "goalie") else ""
    cols["Matchup"] = proj.apply(matchup, axis=1).values if "role" in proj else ""
    out = pd.DataFrame(cols)
    tip = proj.game_id.astype(str).map({g["game_id"]: g["start_utc"] for g in json.loads((RAW / "upcoming.json").read_text())})
    out.insert(4, "Tip (CT)", [tip_label(t) for t in tip])
    out["_tip"] = tip.fillna("").values
    for stat, label in STATS.items():
        mu = proj[stat]
        line = line_for(mu.fillna(0))
        over = [round(100 * ch.over(ix, stat, ln), 1) if m == m else np.nan for ix, m, ln in zip(proj.index, mu, line)]
        out[label] = mu.round(2)
        out[f"{label} Line"] = np.where(mu.notna(), line, np.nan)
        out[f"{label} Over %"] = over
    out = out.dropna(axis=1, how="all")
    sk = out["Pos"] != "G"
    return pd.concat([out[sk].sort_values(["_tip", "Team", "TOI (recent)"], ascending=[True, True, False]), out[~sk]],
                     ignore_index=True).drop(columns="_tip")  # games in start order


LADDERS = {"sog": (1, 2, 3, 4, 5), "pts": (1, 2, 3), "goals": (1, 2), "ast": (1, 2), "hits": (1, 2, 3, 4), "blk": (1, 2, 3),
           "saves": (20, 25, 30, 35)}


def ladders_tab(proj, dists):
    """NHL props are mostly ladders ("2+ shots", "to score a goal"): the chance of reaching each rung, per player."""
    ch = Chances(proj, dists)
    tips = {g["game_id"]: g["start_utc"] for g in json.loads((RAW / "upcoming.json").read_text())}
    rows = []
    for ix, r in proj.iterrows():
        row = {"Player": r["name"], "Team": r.team, "Opp": r.opp, "Date": r.date, "Pos": r.pos, "_tip": tips.get(str(r.game_id), "")}
        for stat, rungs in LADDERS.items():
            if r[stat] != r[stat]:
                continue
            label = {"sog": "SOG", "pts": "Pts", "goals": "Goals", "ast": "Ast", "hits": "Hits", "blk": "Blk", "saves": "Saves"}[stat]
            for k in rungs:
                row[f"{label} {k}+ %"] = round(100 * ch.over(ix, stat, k - 0.5), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    sk = df.Pos != "G"
    return pd.concat([df[sk].sort_values(["_tip", "Team", "Goals 1+ %"], ascending=[True, True, False]), df[~sk]],
                     ignore_index=True).drop(columns="_tip").dropna(axis=1, how="all")  # games in start order


OUT_STATUSES = {"Out", "Injured Reserve", "Suspension", "Suspended"}


def apply_injuries(proj: pd.DataFrame) -> pd.DataFrame:
    """Drop skaters and goalies the injury report rules out; flag day-to-day ones in an 'injury' column."""
    path = RAW / "injuries.json"
    proj = proj.assign(injury="")
    if not path.exists() or proj.empty:
        return proj
    from collector import injury_key
    rep = {r["key"]: r["status"] for r in json.loads(path.read_text())}
    status = proj.name.map(lambda n: rep.get(injury_key(n), ""))
    out = status.isin(OUT_STATUSES)
    if out.any():
        print(f"Injuries: {int(out.sum())} projected players ruled out, {int((status == 'Day-To-Day').sum())} day-to-day")
    return proj[~out].assign(injury=status[~out].values)


def build_tabs():
    p = model.load()
    bt = pd.read_csv(PROCESSED / "backtest.csv")
    mc = pd.read_csv(PROCESSED / "mc_backtest.csv")
    team = pd.read_csv(PROCESSED / "team_backtest.csv")
    dists = pickle.load(open(PROCESSED / "dists.pkl", "rb"))
    proj_all = apply_injuries(model.project(p, dists))
    cutoff = (datetime.now(ET) + timedelta(days=HORIZON_DAYS)).date().isoformat()
    proj = proj_all[proj_all.date <= cutoff]
    tg = pd.read_csv(PROCESSED / "team_games.csv")
    pred = games.project(tg)
    pred = pred[pred.date <= cutoff] if len(pred) else pred
    edges = markets.edges(pred) if len(pred) else pd.DataFrame()
    proj.to_csv(OUTPUT / "projections.csv", index=False)
    e_tab = edges.drop(columns=["game_id", "tip_utc"]) if len(edges) else pd.DataFrame(
        {"Note": ["No live Polymarket NHL prices matched an upcoming game right now."]})
    snap = odds.load() if odds.configured() else None
    best = best_bets_tab(edges, lambda e: e.Game + " · " + e.Market, 3000, market.rule_note())
    tabs = {"Overview": overview_tab(bt, mc, team), "Best Bets": best, "Games vs Polymarket": e_tab,
            "Book Lines": odds.book_lines_tab(snap, proj, Chances(proj, dists)),
            "Game Predictions": game_predictions_tab(pred), "Player Projections": projections_tab(proj, dists),
            "Prop Ladders": ladders_tab(proj, dists),
            "Backtest": backtest_tab(bt), "Model Comparison": models_tab(bt, mc)}
    return tabs, proj, dists, pred, edges


def upcoming_tips():
    up = json.loads((RAW / "upcoming.json").read_text())
    return {g["game_id"]: datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%Y-%m-%d %H:%M")
            for g in up}


__all__ = ["build_tabs", "upcoming_tips", "GOALIE_STATS"]
