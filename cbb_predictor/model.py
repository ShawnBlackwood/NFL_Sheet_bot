"""Team model for college basketball: expected points for each side in every segment (per half for men, per quarter for women, and
the full game), then spread, total and win chance for each segment with normal errors measured in the back-test.

  home / away expected points   gradient boosting on the ratings, form, rest, venue and rank features (one model per segment and side)
  spread, total, winner         margin = home - away, total = home + away; their errors are normal with a spread (sd) measured on the
                                calibration season (2025-26), so P(home wins) = Phi(margin / sd) and any line can be priced.
Back-test: train through 2025-26, score 2026-27 games the model never saw (the sd comes from training through 2024-25 and scoring 2025-26)."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from config import CURRENT_SEASON, LEAGUES, PROCESSED

FEATS = ["neutral", "conf", "rank_h", "rank_a", "off_h", "dfn_h", "off_a", "dfn_a", "n_h", "n_a", "m_h", "m_a", "tot_h", "tot_a", "pf_h",
         "pa_h", "pf_a", "pa_a", "rest_h", "rest_a", "league_avg", "hfa", "er_home", "er_away", "month"]
GBM = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=60, l2_regularization=3.0, random_state=7)


def load(league):
    return pd.read_csv(PROCESSED / f"games_feat_{league}.csv", low_memory=False)


def base_targets(league):
    """Targets modelled directly: the full game and each regulation period."""
    P = LEAGUES[league]["periods"]
    return {"full": ("hf", "af"), **{f"p{k}": (f"hp{k}", f"ap{k}") for k in range(1, P + 1)}}


def segment_defs(league):
    """segment name -> the base targets whose expected points it adds up."""
    if league == "cbb":
        return {"1st Half": ["p1"], "2nd Half": ["p2"], "Full Game": ["full"]}
    return {"Q1": ["p1"], "Q2": ["p2"], "Q3": ["p3"], "Q4": ["p4"], "1st Half": ["p1", "p2"], "2nd Half": ["p3", "p4"], "Full Game": ["full"]}


def fit_predict(train, test, cols_h_a):
    th, ta = cols_h_a
    out = []
    for target in (th, ta):
        m = HistGradientBoostingRegressor(**GBM).fit(train[FEATS], train[target])
        out.append(m.predict(test[FEATS]))
    return out


def predict_all(league, train, test):
    """{base target: (home points, away points)} for the rows of test."""
    return {k: tuple(fit_predict(train, test, cols)) for k, cols in base_targets(league).items()}


def segments(league, preds, df=None):
    """{segment: (expected home, expected away, actual home or None, actual away or None)}."""
    out = {}
    for seg, parts in segment_defs(league).items():
        mh, ma = sum(preds[p][0] for p in parts), sum(preds[p][1] for p in parts)
        if df is not None:
            ah = sum(df[base_targets(league)[p][0]].values for p in parts)
            aa = sum(df[base_targets(league)[p][1]].values for p in parts)
        else:
            ah = aa = None
        out[seg] = (mh, ma, ah, aa)
    return out


def backtest(league):
    d = load(league)
    done = d[(d.played == True)].dropna(subset=["hf", "af"]).copy()  # noqa: E712
    P = LEAGUES[league]["periods"]
    done = done[done[[f"hp{k}" for k in range(1, P + 1)]].notna().all(axis=1)]
    # calibration season: error sizes for the win chances and prices
    tr, cal = done[done.season < CURRENT_SEASON - 1], done[done.season == CURRENT_SEASON - 1]
    sd = {}
    for seg, (mh, ma, ah, aa) in segments(league, predict_all(league, tr, cal), cal).items():
        sd[seg] = {"sd_margin": float(np.std((ah - aa) - (mh - ma))), "sd_total": float(np.std((ah + aa) - (mh + ma))),
                   "bias_margin": float(np.mean((ah - aa) - (mh - ma))), "bias_total": float(np.mean((ah + aa) - (mh + ma)))}
    (PROCESSED / f"params_{league}.json").write_text(json.dumps(sd))
    # evaluation season
    tr, ev = done[done.season < CURRENT_SEASON], done[done.season == CURRENT_SEASON]
    preds = predict_all(league, tr, ev)
    rows = []
    for seg, (mh, ma, ah, aa) in segments(league, preds, ev).items():
        m, t, am, at = mh - ma, mh + ma, ah - aa, ah + aa
        p = np.clip(norm.cdf(m / sd[seg]["sd_margin"]), 0.01, 0.99)
        won, keep = (am > 0).astype(float), am != 0
        # naive baselines: the league's average margin / total in training for this segment
        tr_h = sum(tr[base_targets(league)[x][0]] for x in segment_defs(league)[seg])
        tr_a = sum(tr[base_targets(league)[x][1]] for x in segment_defs(league)[seg])
        rows.append({"League": LEAGUES[league]["label"], "Segment": seg, "Games": int(keep.sum()),
                     "Winner right %": round(100 * np.mean(((p > 0.5) == (won == 1))[keep]), 1),
                     "Home team wins %": round(100 * won[keep].mean(), 1),
                     "Brier": round(float(np.mean(((p - won) ** 2)[keep])), 4),
                     "Brier (home rate)": round(float(np.mean(((float((tr_h > tr_a).mean()) - won) ** 2)[keep])), 4),
                     "Margin miss": round(float(np.mean(np.abs(am - m))), 2), "Margin miss (naive)": round(float(np.mean(np.abs(am - (tr_h - tr_a).mean()))), 2),
                     "Total miss": round(float(np.mean(np.abs(at - t))), 2), "Total miss (naive)": round(float(np.mean(np.abs(at - (tr_h + tr_a).mean()))), 2),
                     "Margin sd": round(sd[seg]["sd_margin"], 2), "Total sd": round(sd[seg]["sd_total"], 2)})
        print(f"  {league} {seg}: winners {rows[-1]['Winner right %']}%, margin miss {rows[-1]['Margin miss']} vs {rows[-1]['Margin miss (naive)']}, "
              f"total miss {rows[-1]['Total miss']} vs {rows[-1]['Total miss (naive)']}", flush=True)
    return pd.DataFrame(rows)


def project(league):
    """One row per upcoming game and segment: expected points, fair spread and total, win chance."""
    d = load(league)
    done = d[d.played == True].dropna(subset=["hf", "af"])  # noqa: E712
    P = LEAGUES[league]["periods"]
    done = done[done[[f"hp{k}" for k in range(1, P + 1)]].notna().all(axis=1)]
    up = d[d.played == False].copy()  # noqa: E712
    if up.empty:
        return pd.DataFrame()
    sd = json.loads((PROCESSED / f"params_{league}.json").read_text())
    rows = []
    for seg, (mh, ma, _, _) in segments(league, predict_all(league, done, up)).items():
        m, t = mh - ma, mh + ma
        for i, g in enumerate(up.itertuples()):
            rows.append({"league": league, "game_id": str(g.game_id), "date": g.date, "start_utc": g.start_utc, "home": g.home, "away": g.away,
                         "home_abbr": g.home_abbr, "away_abbr": g.away_abbr, "neutral": g.neutral, "rank_h": g.rank_h, "rank_a": g.rank_a,
                         "segment": seg, "pts_home": mh[i], "pts_away": ma[i], "margin": m[i], "total": t[i],
                         "p_home": float(norm.cdf(m[i] / sd[seg]["sd_margin"])), "sd_margin": sd[seg]["sd_margin"], "sd_total": sd[seg]["sd_total"]})
    return pd.DataFrame(rows)
