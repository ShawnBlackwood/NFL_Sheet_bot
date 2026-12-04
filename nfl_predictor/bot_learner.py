"""Bot 4 — Learner: checks every prediction against what happened and improves the others.

Runs twice per pipeline:

  python bot_learner.py learn    (after the compiler, before the predictor)
      1. grade   every stored prediction whose game is final (games, props, Polymarket bets)
      2. tune    once a week, champion/challenger model selection on a time-ordered holdout
      3. calibrate  per-stat corrections from recent graded props, shrunk toward "no change"
      4. decide  adjust bet thresholds from the real track record (results and closing-line value)

  python bot_learner.py record   (after the predictor)
      stores this run's predictions, picks Best Bets with fractional-Kelly stakes, and writes
      the Learning report.

Memory lives in data/memory/ (or $NFL_MEMORY_DIR). GitHub Actions keeps it on the
`nfl-model-memory` branch so it survives between runs. On the first run it is seeded by
replaying the current season week by week (walk-forward: each week predicted only from
games before it), so learning starts with real out-of-sample history.
"""
import copy
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, MEMORY, OUTPUT, POLYMARKET_MIN_LIQUIDITY, PROCESSED, STAT_COLUMNS

ET = ZoneInfo("America/New_York")
FILES = {"games": "game_predictions.csv.gz", "props": "prop_predictions.csv.gz", "markets": "market_bets.csv.gz"}
STATE_FILE = MEMORY / "state.json"
GROUP_OF = {"QB": "QB", "RB": "RB", "WR": "WR/TE", "TE": "WR/TE"}
CONTINUOUS_STATS = {"Pass Yards", "Pass+Rush Yds", "Rush Yards", "Receiving Yards", "Rush+Rec Yds", "Fantasy Score"}

CAL_WINDOW_WEEKS = 6     # calibration looks at the most recent weeks only, so it tracks drift
CAL_PRIOR_N = 400        # shrinkage: a correction gets weight n / (n + CAL_PRIOR_N)
VALIDATE_WEEKS = 8       # weeks of self-test before a correction may go live
MIN_GAIN = 0.001         # required average improvement in log score per prediction
RETUNE_EVERY = timedelta(days=6)
PROMOTE_MARGIN = 0.01    # a setting must beat the default's error by at least 1% ...
PROMOTE_T = 2.0          # ... and the gain must be statistically clear (paired t-stat on held-out games)
from core.market import DEFAULT_W, bet_ok, blend, clv_table, fair_price, load_rule, pair_spread, tune_rule, weight  # noqa: E402

MAX_TRUSTED_EDGE = 0.15  # bigger gaps vs the market are far more often model error than opportunity
# Best Bets are stricter. On Week 11 Sunday (367 pre-game prices with 3+ points of edge) the bigger the
# claimed edge the worse it did: 3-6 pts won 54%, 6-10 pts 48%, 10-15 pts 43% (the market priced
# them 55-57%). Player props also lost money while spreads made it, so props need a higher floor.
MAX_BET_EDGE = 0.08
PROP_EDGE_FLOOR = 0.07
PROP_MIN_LIQUIDITY_BEST = 1000  # player props need a real order book to be a Best Bet

# Model settings that compete for each target.
CANDIDATES = [
    {"name": "gbm-d3", "params": {}, "decay": 1.0},
    {"name": "gbm-d3-recent", "params": {}, "decay": 0.7},
    {"name": "gbm-d4-slow", "params": {"max_depth": 4, "learning_rate": 0.03, "max_iter": 500, "min_samples_leaf": 40},
     "decay": 1.0},
    {"name": "gbm-d2-fast", "params": {"max_depth": 2, "learning_rate": 0.08, "max_iter": 300, "min_samples_leaf": 20},
     "decay": 0.85},
    {"name": "gbm-d3-reg", "params": {"max_iter": 400, "min_samples_leaf": 60, "l2_regularization": 5.0}, "decay": 0.85},
]
DEFAULT_DECISIONS = {"min_edge_game": 0.03, "min_edge_prop": 0.06, "kelly_fraction": 0.25, "max_stake": 0.02,
                     "max_exposure": 0.10, "pp_margin": 0.02, "market_weight": DEFAULT_W, "log": []}


# ------------------------------------------------------------------ storage
def now_utc():
    return datetime.now(timezone.utc)


def load(name) -> pd.DataFrame:
    path = MEMORY / FILES[name]
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()


def save(name, df):
    df.to_csv(MEMORY / FILES[name], index=False, compression="gzip")


def state() -> dict:
    st = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    st.setdefault("registry", {})
    st.setdefault("calibration", {})
    st.setdefault("decisions", copy.deepcopy(DEFAULT_DECISIONS))
    return st


def save_state(st):
    STATE_FILE.write_text(json.dumps(st, indent=2, default=float))


def upsert(old: pd.DataFrame, new: pd.DataFrame, key: list, keep_first=()) -> pd.DataFrame:
    """Replace rows by key, carrying over columns in keep_first from the existing row."""
    if old.empty:
        return new.reset_index(drop=True)
    new = new.copy()
    if keep_first:
        first = old.set_index(key)[list(keep_first)]
        idx = pd.MultiIndex.from_frame(new[key]) if len(key) > 1 else pd.Index(new[key[0]])
        for c in keep_first:
            prev = first[c].reindex(idx).values
            new[c] = np.where(pd.notna(prev), prev, new[c].values)
    old_keys = old[key].astype(str).agg("|".join, axis=1)
    new_keys = set(new[key].astype(str).agg("|".join, axis=1))
    return pd.concat([old[~old_keys.isin(new_keys)], new], ignore_index=True)


# ------------------------------------------------------------- model registry
def champion(key: str) -> dict:
    """The model settings currently trusted for a target (default until a challenger wins)."""
    return state()["registry"].get(key, CANDIDATES[0])


def retune(hist: pd.DataFrame, st: dict):
    """Champion/challenger on a time-ordered holdout (trained on earlier seasons, scored on the
    current one). The default setting stays champion unless another setting beats it by at
    least 1% AND the improvement is statistically clear (paired t-stat >= 2), so a lucky week
    cannot swap models. Touchdown probabilities use the average of all settings instead."""
    import bot_predictor as bp

    changes = []
    default = CANDIDATES[0]
    for group, positions in bp.GROUPS.items():
        h = hist[hist.position.isin(positions)]
        for stat in bp.PLAYER_TARGETS[positions[0]]:
            key = f"{group}|{stat}"
            rows = h[h[stat].notna()]
            test_season = CURRENT_SEASON if (rows.season == CURRENT_SEASON).sum() >= 200 else CURRENT_SEASON - 1
            tr, te = rows[rows.season < test_season], rows[rows.season == test_season]
            errors = {cfg["name"]: np.abs(bp.fit_gbm(tr, stat, cfg).predict(te[bp.PLAYER_X]).clip(0) - te[stat].values)
                      for cfg in CANDIDATES}
            scores = {k: float(v.mean()) for k, v in errors.items()}
            tstats = {}
            for k, v in errors.items():
                diff = errors[default["name"]] - v
                sd = diff.std(ddof=1)
                tstats[k] = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
            eligible = [k for k in scores if k != default["name"] and tstats[k] >= PROMOTE_T
                        and scores[k] < scores[default["name"]] * (1 - PROMOTE_MARGIN)]
            pick = min(eligible, key=scores.get) if eligible else default["name"]
            current = st["registry"].get(key, default)
            cfg = next(c for c in CANDIDATES if c["name"] == pick)
            if pick != current["name"]:
                changes.append(f"{key}: {current['name']} -> {pick} (MAE {scores[current['name']]:.3f} -> "
                               f"{scores[pick]:.3f}, t={tstats[pick]:.1f} vs default)")
            st["registry"][key] = {**cfg, "score": scores[pick], "scores": scores, "tstats": tstats,
                                   "metric": "MAE", "tested_on": int(test_season),
                                   "since": current.get("since") if pick == current["name"] else now_utc().date().isoformat()}
    for g in bp.GROUPS:
        st["registry"].pop(f"{g}|anytime_td", None)  # TD odds now average every setting
    st["last_retune"] = now_utc().isoformat()
    st.setdefault("model_changes", []).extend(
        [{"date": now_utc().date().isoformat(), "change": c} for c in changes])
    print(f"Learner: retuned {len(st['registry'])} models, {len(changes)} changed")
    for c in changes:
        print("   ", c)


# ---------------------------------------------------------------- calibration
def calibrated(group: str, label: str, base):
    """Baseline distribution plus the correction learned from recent live results."""
    c = state()["calibration"].get(f"{group}|{label}")
    d = copy.copy(base)
    if not c or not c.get("active"):
        return d
    if (base.dist == "poisson") != ("ratio_eff" in c):
        return d  # the stat switched model family since this correction was learned: it no longer fits, so leave it out
    if base.dist == "poisson":
        d.b = base.b * c["ratio_eff"]
    else:
        sh, k = c["shift_eff"], c["spread_eff"]
        d.a, d.b = base.a + sh * base.c, base.b + sh * base.d
        d.c, d.d, d.floor = base.c * k, base.d * k, base.floor * k
    return d


def pit(dist, center, scale, y):
    """Where the actual result fell in the predicted distribution (0-1; uniform if calibrated)."""
    from bot_predictor import over_prob
    dist, center, scale, y = (np.asarray(v) for v in (dist, center, scale, y))
    out = np.empty(len(y))
    for d in np.unique(dist):
        m = dist == d
        lo = np.asarray(over_prob(d, center[m].astype(float), scale[m].astype(float), y[m].astype(float) - 0.5), float)
        hi = np.asarray(over_prob(d, center[m].astype(float), scale[m].astype(float), y[m].astype(float) + 0.5), float)
        out[m] = 1 - 0.5 * (lo + hi)
    return out


def recent(df, weeks=CAL_WINDOW_WEEKS):
    order = df.season * 100 + df.week
    last = sorted(order.unique())[-weeks:]
    return df[order.isin(last)]


def _correction(d: pd.DataFrame) -> dict:
    """Shift/spread (or ratio for counts) of recent results vs the baseline distribution."""
    n = len(d)
    w = n / (n + CAL_PRIOR_N)
    y = d.actual.astype(float).values
    if (d.dist == "poisson").all():
        ratio = (y.sum() + 1) / (d.base_center.astype(float).sum() + 1)
        return {"n": n, "weight": w, "ratio": ratio, "ratio_eff": float(np.clip(1 + w * (ratio - 1), 0.6, 1.6))}
    t = np.where(d.dist == "sqrtnormal", np.sqrt(np.clip(y, 0, None)), y)
    z = np.clip((t - d.base_center.astype(float)) / d.base_scale.astype(float), -4, 4)
    shift, spread = float(np.mean(z)), float(np.std(z))
    return {"n": n, "weight": w, "shift": shift, "spread": spread,
            "shift_eff": w * shift, "spread_eff": float(np.clip(1 + w * (spread - 1), 0.7, 1.5))}


def _apply(c, dist, bc, bs):
    if not c:
        return bc, bs
    if "ratio_eff" in c:
        return bc * c["ratio_eff"], bs
    return bc + c["shift_eff"] * bs, bs * c["spread_eff"]


def _nll(dist, y, c, s):
    """Negative log-likelihood of the actual result (a proper score: lower is better)."""
    y = np.asarray(y, float)
    if dist == "poisson":
        mu = np.maximum(c, 1e-6)
        return mu - y * np.log(mu) + np.array([math.lgamma(v + 1) for v in y])
    t = np.sqrt(np.clip(y, 0, None)) if dist == "sqrtnormal" else y
    s = np.maximum(s, 1e-6)
    return np.log(s) + 0.5 * ((t - c) / s) ** 2


def update_calibration(st, props: pd.DataFrame):
    """Learn a correction per stat, but switch it on only if it has earned it.

    The learner replays its own rule week by week: for each recent week, a correction is
    learned from the weeks before it and applied to that week. Only when that consistently
    improves the score of real outcomes does the correction go live. Otherwise the stat
    keeps its baseline, which avoids chasing noise."""
    g = props[props.status == "graded"].copy() if len(props) else props
    st["calibration"] = {}
    if g.empty:
        return
    g["group"] = g.position.map(GROUP_OF)
    g["wk"] = g.season * 100 + g.week
    for (group, stat), d in g.groupby(["group", "stat"]):
        weeks = sorted(d.wk.unique())
        gains = []
        for wk in weeks[-VALIDATE_WEEKS:]:
            prior = d[d.wk < wk]
            if prior.wk.nunique() < 2:
                continue
            c = _correction(recent(prior))
            cur = d[d.wk == wk]
            dist = cur.dist.iloc[0]
            bc, bs = cur.base_center.astype(float).values, cur.base_scale.astype(float).values
            cc, cs = _apply(c, dist, bc, bs)
            gains.append(float(np.mean(_nll(dist, cur.actual, bc, bs) - _nll(dist, cur.actual, cc, cs))))
        c = _correction(recent(d))
        gain = float(np.mean(gains)) if gains else 0.0
        c.update({"validation_weeks": len(gains), "validation_gain": gain,
                  "active": len(gains) >= 4 and gain > MIN_GAIN and sum(x > 0 for x in gains) > len(gains) / 2})
        st["calibration"][f"{group}|{stat}"] = c


# --------------------------------------------------------------------- grading
def kickoff_passed(kickoffs: pd.Series) -> np.ndarray:
    now_et = datetime.now(ET).replace(tzinfo=None)
    return (pd.to_datetime(kickoffs) <= now_et).values


def drop_in_play(mb: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Remove Polymarket prices captured after kickoff (live in-game prices).

    Rows first seen after kickoff are dropped; a pre-game row whose latest price was taken
    in-game loses that price (it is not a closing price). Safe to run on every pass."""
    if mb.empty or "game_id" not in mb:
        return mb
    ko = pd.to_datetime(mb.game_id.map(games.kickoff))
    ko_utc = ko.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
    first = pd.to_datetime(mb.first_seen, errors="coerce")
    last = pd.to_datetime(mb.last_seen, errors="coerce")
    mb = mb[~(ko_utc.notna() & (first >= ko_utc))].copy()
    late = ko_utc.reindex(mb.index).notna() & (last.reindex(mb.index) >= ko_utc.reindex(mb.index))
    mb.loc[late, ["last_price", "last_prob"]] = np.nan
    return mb


def grade(st):
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    pg = pd.read_csv(PROCESSED / "player_games.csv", low_memory=False,
                     usecols=["game_id", "player_id", "played"] + list(STAT_COLUMNS.values()))
    pg = pg[pg.played == True].drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])  # noqa: E712
    played = games.played.astype(bool)
    # Player results need the stats file, which lands hours after the final score.
    stats_final = games.stats_final.astype(bool) if "stats_final" in games else played

    gp = load("games")
    if len(gp):
        fin = gp.game_id.map(played).fillna(False).astype(bool)
        gp["actual_margin"] = gp.game_id.map(games.result).where(fin)
        gp["actual_total"] = gp.game_id.map(games.total).where(fin)
        save("games", gp)

    pp = load("props")
    if len(pp):
        fin = pp.game_id.map(stats_final).fillna(False).astype(bool).values
        idx = pd.MultiIndex.from_arrays([pp.game_id, pp.player_id])
        actual = np.full(len(pp), np.nan)
        for label, col in STAT_COLUMNS.items():
            m = (pp.stat == label).values
            if m.any():
                actual[m] = pg[col].reindex(idx[m]).values
        has_row = pd.Series(idx.isin(pg.index), index=pp.index).values
        pp["actual"] = np.where(fin & has_row, np.nan_to_num(actual), np.nan)
        pp["status"] = np.where(~fin, "pending", np.where(has_row, "graded", "void (did not play)"))
        save("props", pp)

    mb = load("markets")
    if len(mb):
        res = []
        for r in mb.itertuples():
            fin = bool((stats_final if r.s_type == "player" else played).get(r.game_id, False))
            if not fin:
                res.append(np.nan)
                continue
            gm = games.loc[r.game_id]
            if r.s_type == "player":
                k = (r.game_id, r.s_player)
                if k not in pg.index:
                    res.append(np.nan)  # void
                    continue
                v = float(np.nan_to_num(pg.loc[k, STAT_COLUMNS[r.s_stat]]))
                res.append(0.5 if v == r.s_line else float((v - r.s_line) * r.s_dir > 0))
                continue
            if r.s_type == "margin":
                margin = gm.result if r.s_team == gm.home_team else -gm.result
                v = margin + r.s_line
                res.append(0.5 if v == 0 else float(v > 0))
                continue
            v = gm.total if r.s_type == "total" else (gm.home_score if r.s_team == gm.home_team else gm.away_score)
            res.append(0.5 if v == r.s_line else float((v - r.s_line) * r.s_dir > 0))
        mb["result"] = res
        save("markets", mb)
    import picks as picks_mod
    pk = picks_mod.grade()
    print(f"Learner: graded {int((pk.result.isin(['HIT', 'MISS'])).sum()) if len(pk) else 0} suggested picks")
    print(f"Learner: graded {int((pp.status == 'graded').sum()) if len(pp) else 0} props, "
          f"{int(gp.actual_margin.notna().sum()) if len(gp) else 0} games, "
          f"{int(mb.result.notna().sum()) if len(mb) else 0} market bets")


# ------------------------------------------------------------------- decisions
def update_decisions(st):
    """Tighten or loosen bet thresholds based on the real track record, at most once a week."""
    dec = st["decisions"]
    mb = load("markets")
    if len(mb) and "result" in mb and mb.result.notna().any():
        # How far to trust the model against the market: fitted on every graded pre-game price, pulled toward a cautious default.
        g = mb[mb.result.isin([0, 1]) & mb.entry_prob.notna() & mb.entry_price.notna()].copy()
        # fitted against the market's own chance (buy price with the spread taken out), not the buy price: Dec 4, 2026 audit
        g["fair"] = fair_price(g.market_id, g.entry_price)
        old_w = dec.get("market_weight", DEFAULT_W)
        dec["market_weight"] = weight(MEMORY / "market_weight.json", g.entry_prob, g.fair, g.result)
        if abs(dec["market_weight"] - old_w) > 0.05:
            print(f"Learner decision: market_weight {old_w:.2f} -> {dec['market_weight']:.2f} (n={len(g)} graded prices)")
        # each kind of market (moneyline, spread, total, team total, player prop) also learns its own weight, the overall one
        # standing in until that kind has history of its own
        by = {}
        for typ, d in g.groupby("type"):
            slug = str(typ).lower().replace(" ", "_")
            by[str(typ)] = weight(MEMORY / f"market_weight_{slug}.json", d.entry_prob, d.fair, d.result, default=dec["market_weight"])
        dec["market_weight_by_type"] = by
        # the shared bet rule, judged on the anchored edge, checked on the newest bets and paused if clearly losing
        r = g.drop_duplicates("market_id").sort_values("first_seen", kind="stable")
        wt = r.type.astype(str).map(by).fillna(dec["market_weight"]).astype(float)
        tune_rule(MEMORY / "bet_rule.json", r.entry_prob.values, r.entry_price.values, r.result.astype(float).values,
                  p_adj=blend(r.entry_prob, r.fair, wt))
    last = dec.get("last_update")
    if last and now_utc() - datetime.fromisoformat(last) < timedelta(days=6):
        return
    notes = []
    if len(mb) and "rec_price" in mb and "result" in mb:
        rec = mb[mb.rec_price.notna() & mb.result.notna()]
        for kind, key in [("game", "min_edge_game"), ("prop", "min_edge_prop")]:
            sub = rec[(rec.type == "Player Prop") == (kind == "prop")]
            if len(sub) < 30:
                continue
            roi = float(np.mean(np.where(sub.result == 1, 1 / sub.rec_price - 1, np.where(sub.result == 0.5, 0, -1))))
            clv = float(np.nanmean(sub.last_price - sub.rec_price)) if sub.last_price.notna().any() else 0.0
            old = dec[key]
            if clv < 0 or roi < -0.05:
                dec[key] = min(old + 0.01, 0.12)
            elif clv > 0.005 and roi > 0:
                dec[key] = max(old - 0.005, 0.02)
            if dec[key] != old:
                notes.append(f"{key} {old:.3f} -> {dec[key]:.3f} (n={len(sub)}, ROI {roi:+.1%}, CLV {100 * clv:+.1f}c)")
    import picks as picks_mod
    # Saved with the memory by the publisher (data/output is fresh on every GitHub run).
    log_path = next((p for p in (MEMORY / "prop_log.csv", OUTPUT / "prop_log.csv") if p.exists()), MEMORY / "prop_log.csv")
    frames = []
    if log_path.exists():
        pl = pd.read_csv(log_path, keep_default_na=False)
        frames.append(pl[pl.result.isin(["HIT", "MISS"])][["lean_pct", "result"]])
    pk = picks_mod.load()
    if len(pk):
        frames.append(pk[pk.result.isin(["HIT", "MISS"])][["lean_pct", "result"]])
    if frames:
        g = pd.concat(frames, ignore_index=True)
        if len(g) >= 20:
            predicted = pd.to_numeric(g.lean_pct, errors="coerce").mean() / 100
            realized = (g.result == "HIT").mean()
            w = len(g) / (len(g) + 50)
            old = dec["pp_margin"]
            dec["pp_margin"] = float(np.clip(0.02 + w * max(0.0, predicted - realized), 0.01, 0.08))
            if abs(dec["pp_margin"] - old) > 1e-4:
                notes.append(f"pp_margin {old:.3f} -> {dec['pp_margin']:.3f} (n={len(g)} graded picks, predicted "
                             f"{predicted:.1%}, hit {realized:.1%})")
    dec["last_update"] = now_utc().isoformat()
    dec["log"] = (dec.get("log", []) + [{"date": now_utc().date().isoformat(), "change": n} for n in notes])[-50:]
    for n in notes:
        print("Learner decision:", n)


def best_bets(edges: pd.DataFrame, dec: dict) -> pd.DataFrame:
    """Bets that clear the learned edge threshold, one per game, sized by
    fractional Kelly and capped per bet and in total."""
    if edges.empty:
        return pd.DataFrame()
    e = edges.copy()
    game = e.type != "Player Prop"
    # Anchor to the market: the stake and the bet's expected value use a probability moved only part of the way from the
    # price toward the model (weight learned from graded history), not the raw model number. The learned thresholds below
    # still judge the raw gap, and the anchored edge must stay positive.
    e["model_raw"], e["edge_raw"] = e.model_prob, e.edge
    w_all = dec.get("market_weight", DEFAULT_W)
    w = e.type.map(dec.get("market_weight_by_type", {})).fillna(w_all).astype(float)  # each market kind's learned weight
    fair = fair_price(e.market_id, e.price) if "market_id" in e else e.price  # the market's own chance; the edge stays vs the buy price
    e["model_prob"] = blend(e.model_raw, fair, w)
    e["edge"] = e.model_prob - e.price
    # An edge bigger than MAX_TRUSTED_EDGE against a real market is usually a model miss.
    prop_floor = max(dec["min_edge_prop"], PROP_EDGE_FLOOR)
    # The shared bet rule (core.market): an anchored edge of 2.5+ pts, a raw gap up to 12, a 15-75c price, a real two-sided book, paused when clearly losing. It applies on top
    # of the NFL bot's own learned thresholds.
    spread = pair_spread(e.market_id, e.price) if "market_id" in e else None
    load_rule(MEMORY / "bet_rule.json")
    ok = bet_ok(e.model_raw, e.price, spread, p_adj=e.model_prob) & (e.edge_raw <= MAX_BET_EDGE) & (e.edge >= 0.01) & (
        (game & (e.edge_raw >= dec["min_edge_game"]) & (e.liquidity >= POLYMARKET_MIN_LIQUIDITY)) |
        (~game & (e.edge_raw >= prop_floor) & (e.liquidity >= PROP_MIN_LIQUIDITY_BEST)))
    e = e[ok].copy()
    if e.empty:
        return e
    e["kelly"] = (e.model_prob - e.price) / (1 - e.price)
    e["stake"] = np.minimum(dec["kelly_fraction"] * e.kelly, dec["max_stake"])
    e["ev"] = e.stake * e.edge / e.price
    e = e.sort_values("ev", ascending=False).drop_duplicates("game_id")  # one bet per game: every line on it rides on one call
    e["stake"] = e.stake * min(1.0, dec["max_exposure"] / max(e.stake.sum(), 1e-9))
    return e.head(12).reset_index(drop=True)


# ------------------------------------------------------------------ recording
def record(st):
    preds = pd.read_csv(OUTPUT / "game_predictions.csv")
    dists = pd.read_csv(OUTPUT / "prop_distributions.csv")
    edges_path = OUTPUT / "polymarket_edges.csv"
    edges = pd.read_csv(edges_path) if edges_path.exists() and edges_path.stat().st_size > 5 else pd.DataFrame()
    games = pd.read_csv(PROCESSED / "games.csv").set_index("game_id")
    stamp = now_utc().strftime("%Y-%m-%d %H:%M")

    # Only store predictions made before kickoff: that is what can be graded fairly.
    pre = ~kickoff_passed(preds.game_id.map(games.kickoff))
    g = preds[pre]
    if len(g):
        new = pd.DataFrame({"game_id": g.game_id, "season": g.season, "week": g.week, "home": g.home_team,
                            "away": g.away_team, "pred_margin": g.pred_margin, "pred_total": g.pred_total,
                            "home_win_prob": g.home_win_prob, "stats_margin": g.model_result, "stats_total": g.model_total,
                            "vegas_spread": g.spread_line, "vegas_total": g.total_line, "vegas_home_prob": g.vegas_home_prob,
                            "first_logged": stamp, "last_logged": stamp, "source": "live"})
        save("games", upsert(load("games"), new, ["game_id"], keep_first=["first_logged"]))

    pre_p = ~kickoff_passed(dists.game_id.map(games.kickoff))
    d = dists[pre_p]
    if len(d):
        new = d[["game_id", "season", "week", "player_id", "player", "team", "position", "stat", "projection",
                 "center", "scale", "dist", "base_center", "base_scale"] + (["inj_factor"] if "inj_factor" in d else [])].assign(
            first_logged=stamp, last_logged=stamp, source="live", status="pending")
        save("props", upsert(load("props"), new, ["game_id", "player_id", "stat"], keep_first=["first_logged"]))

    if len(edges) and "game_id" in edges:  # never bet on, or learn from, games already under way
        edges = edges[~kickoff_passed(edges.game_id.map(games.kickoff))]
    bets = best_bets(edges, st["decisions"])
    if len(edges):
        e = edges.assign(last_price=edges.price, last_prob=edges.model_prob, last_seen=stamp,
                         entry_price=edges.price, entry_prob=edges.model_prob, first_seen=stamp)
        rec_keys = set(zip(bets.market_id.astype(str), bets.outcome)) if len(bets) else set()
        is_rec = [(str(m), o) in rec_keys for m, o in zip(e.market_id, e.outcome)]
        e["rec_price"] = np.where(is_rec, e.price, np.nan)
        e["rec_prob"] = np.where(is_rec, e.model_prob, np.nan)
        stakes = dict(zip(zip(bets.market_id.astype(str), bets.outcome), bets.stake)) if len(bets) else {}
        e["rec_stake"] = [stakes.get((str(m), o), np.nan) for m, o in zip(e.market_id, e.outcome)]
        cols = ["market_id", "outcome", "game_id", "game", "type", "side", "s_type", "s_team", "s_line", "s_dir",
                "s_player", "s_stat", "entry_price", "entry_prob", "first_seen", "rec_price", "rec_prob", "rec_stake",
                "last_price", "last_prob", "last_seen", "liquidity"]
        e = e.reindex(columns=cols)
        e["market_id"] = e.market_id.astype(str)
        old = drop_in_play(load("markets"), games)
        if len(old):
            old["market_id"] = old.market_id.astype(str)
        e = upsert(old, e, ["market_id", "outcome"],
                   keep_first=["entry_price", "entry_prob", "first_seen", "rec_price", "rec_prob", "rec_stake"])
        save("markets", e)
    bets.to_csv(OUTPUT / "best_bets.csv", index=False)
    import picks as picks_mod
    sugg = picks_mod.suggest(dists, st["decisions"]["pp_margin"], MAX_TRUSTED_EDGE, stamp)
    all_picks = picks_mod.store(sugg, kickoff_passed)
    picks_mod.write_outputs(all_picks, int(preds.week.min()) if len(preds) else None)
    print(f"Learner: {len(sugg)} suggested picks this run")
    # Hand the latest projections to the Picker bot, which runs on its own schedule.
    latest = MEMORY / "latest"
    latest.mkdir(exist_ok=True)
    for name in ("prop_distributions.csv", "player_projections.csv", "game_predictions.csv"):
        src = OUTPUT / name
        if src.exists():
            (latest / name).write_bytes(src.read_bytes())
    report(st).to_csv(OUTPUT / "learning_report.csv", index=False)
    print(f"Learner: stored {len(g)} game / {len(d)} prop / {len(edges)} market predictions; {len(bets)} best bets")


# --------------------------------------------------------------------- report
def report(st) -> pd.DataFrame:
    rows = []

    def add(section, item, n, metric, model, bench, detail=""):
        rows.append([section, item, n, metric, model, bench, detail])

    gp = load("games")
    if len(gp) and gp.actual_margin.notna().any():
        g = gp[gp.actual_margin.notna() & (gp.actual_margin != 0)]
        for wk, d in g.groupby("week"):
            won = (d.actual_margin > 0).astype(float)
            add("Games by week", f"Week {wk}", len(d), "Winner accuracy",
                float(np.mean((d.home_win_prob > 0.5) == (won == 1))),
                float(np.mean((d.vegas_home_prob > 0.5) == (won == 1))), "benchmark: Vegas favorite")
            add("Games by week", f"Week {wk}", len(d), "Win prob Brier (lower=better)",
                float(np.mean((d.home_win_prob - won) ** 2)), float(np.mean((d.vegas_home_prob - won) ** 2)),
                "benchmark: Vegas no-vig")
            add("Games by week", f"Week {wk}", len(d), "Margin error (pts)",
                float(np.mean(np.abs(d.pred_margin - d.actual_margin))),
                float(np.mean(np.abs(d.vegas_spread - d.actual_margin))), "benchmark: Vegas spread")

    pp = load("props")
    if len(pp) and (pp.status == "graded").any():
        g = pp[pp.status == "graded"].copy()
        g["group"] = g.position.map(GROUP_OF)
        g["u"] = pit(g.dist, g.center.astype(float), g.scale.astype(float), g.actual.astype(float))
        for wk, d in g.groupby("week"):
            add("Props by week", f"Week {wk}", len(d), "Actual inside predicted 80% range",
                float(np.mean(d.u.between(0.1, 0.9))), 0.80, "target 80%; lower means ranges too narrow")
        rg = recent(g)
        for (grp, stat), d in rg.groupby(["group", "stat"]):
            item = f"{grp} {stat}"
            add("Props by stat (recent weeks)", item, len(d), "Actual inside predicted 80% range",
                float(np.mean(d.u.between(0.1, 0.9))), 0.80, "target 80%")
            if stat in CONTINUOUS_STATS:  # for low counts (TDs, catches) the median is not a fair line
                add("Props by stat (recent weeks)", item, len(d), "Over the fair line",
                    float(np.mean(d.u > 0.5)), 0.50, "target 50%; above means projections run low")
            c = st["calibration"].get(f"{grp}|{stat}")
            if c:
                corr = (f"center x{c['ratio_eff']:.2f}" if "ratio_eff" in c else
                        f"center {c['shift_eff']:+.2f} sd, spread x{c['spread_eff']:.2f}")
                status = "ACTIVE" if c.get("active") else "off (did not beat baseline in self-test)"
                add("Learned corrections", item, c["n"], "Self-test gain in log score per prediction",
                    c.get("validation_gain"), MIN_GAIN, f"{status}; {corr}; {c.get('validation_weeks', 0)} weeks tested")

    mb = load("markets")
    if len(mb) and "result" in mb and mb.result.notna().any():
        s = mb[mb.result.notna() & (mb.result != 0.5)]
        add("Polymarket", "All tracked prices", len(s), "Brier (lower=better)",
            float(np.mean((s.entry_prob - s.result) ** 2)), float(np.mean((s.entry_price - s.result) ** 2)),
            "model fair % vs Polymarket price")
        r = s[s.rec_price.notna()]
        if len(r):
            roi = float(np.mean(np.where(r.result == 1, 1 / r.rec_price - 1, -1)))
            add("Polymarket", "Best Bets", len(r), "Win rate", float(r.result.mean()), float(r.rec_price.mean()),
                "benchmark: average price paid")
            add("Polymarket", "Best Bets", len(r), "ROI per $1 staked", roi, 0.0, "")
            add("Polymarket", "Best Bets", len(r), "Closing-line value (cents)",
                float(100 * np.nanmean(r.last_price - r.rec_price)) if r.last_price.notna().any() else None, 0.0,
                "positive = market moved toward the model (pre-game prices only)")

    if len(mb) and "last_price" in mb:
        t = mb[mb.entry_prob.notna() & mb.entry_price.notna() & mb.last_price.notna()]
        t = t[t.entry_prob > t.entry_price]  # the side the bot would have taken
        ct = clv_table(t.entry_prob, t.entry_price, t.last_price, t.result if "result" in t else None)
        for r in ct.itertuples(index=False):
            add("Closing line", f"Bot's edge: {r[0]}", int(r[1]), "Avg CLV (cents)", float(r[3]), 0.0,
                f"market moved our way {r[4]:.0f}% of the time; graded win rate {r[6]}%, ROI {r[7]}% at the entry price")
    for key, v in sorted(st["registry"].items()):
        add("Models (champion)", key, None, v.get("metric", "MAE"), v.get("score"),
            min(v.get("scores", {}).values()) if v.get("scores") else None,
            f"champion {v['name']} since {v.get('since', '')}; benchmark = best of {len(CANDIDATES)} settings on the "
            f"{v.get('tested_on', '')} season; a setting replaces the default only with t-stat >= {PROMOTE_T:g}")
    import picks as picks_mod
    for item, n, hit, lean in picks_mod.record_summary(picks_mod.load()):
        add("Suggested picks", item, n, "Hit rate", float(hit), float(lean),
            "benchmark: the model's average lean; 2-pick Power break-even is 57.7%")
    dec = st["decisions"]
    add("Decisions", "Market weight (0 = trust the price, 1 = trust the model)", None, "weight", dec.get("market_weight", DEFAULT_W), None,
        "fitted on graded prices; stakes and expected value use the model moved only this far from the market price")
    for typ, wt in sorted(dec.get("market_weight_by_type", {}).items()):
        add("Decisions", f"Market weight, {typ}", None, "weight", wt, dec.get("market_weight", DEFAULT_W),
            "learned on this kind's graded prices (benchmark: the overall weight it starts from)")
    add("Decisions", "Min edge, game markets", None, "threshold", dec["min_edge_game"], None, "learned from results and CLV")
    add("Decisions", "Min edge, player props", None, "threshold", dec["min_edge_prop"], None, "learned from results and CLV")
    add("Decisions", "PrizePicks safety margin", None, "added to break-even", dec["pp_margin"], None,
        "learned from your Prop Log")
    add("Decisions", "Stake sizing", None, "Kelly fraction", dec["kelly_fraction"], None,
        f"max {dec['max_stake']:.0%} per bet, {dec['max_exposure']:.0%} total")
    for c in (st.get("model_changes", []) + dec.get("log", []))[-15:]:
        add("Change log", c["date"], None, "", None, None, c["change"])
    df = pd.DataFrame(rows, columns=["Section", "Item", "N", "Metric", "Model", "Benchmark", "Detail"])
    for col in ["Model", "Benchmark"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(3)
    return df


# --------------------------------------------------------------------- backfill
def backfill(st):
    """Seed memory by replaying the current season week by week, using only earlier games."""
    import bot_predictor as bp

    g = bp.game_frame()
    weeks = sorted(g[(g.season == CURRENT_SEASON) & g.played].week.unique())
    games_rows, prop_rows = [], []
    for wk in weeks:
        rows = g[(g.season == CURRENT_SEASON) & (g.week == wk) & g.played]
        cutoff = rows.kickoff.min()
        models, weights, rep, resid = bp.fit_team(g, cutoff=cutoff, save=False)
        pr = bp.predict_games(g, models, weights, rep, resid=resid, rows=rows)
        games_rows.append(pd.DataFrame({
            "game_id": pr.game_id, "season": pr.season, "week": pr.week, "home": pr.home_team, "away": pr.away_team,
            "pred_margin": pr.pred_margin, "pred_total": pr.pred_total, "home_win_prob": pr.home_win_prob,
            "stats_margin": pr.model_result, "stats_total": pr.model_total, "vegas_spread": pr.spread_line,
            "vegas_total": pr.total_line, "vegas_home_prob": pr.vegas_home_prob,
            "first_logged": str(cutoff), "last_logged": str(cutoff), "source": "backfill"}))

    p = bp.player_frame()
    hist = p[(p.played == True) & (p.career_games > 0)]  # noqa: E712
    for group, positions in bp.GROUPS.items():
        h = hist[hist.position.isin(positions)]
        for stat in list(bp.PLAYER_TARGETS[positions[0]]) + ["total_tds"]:
            label = bp.STAT_LABELS[stat]
            is_td = stat == "total_tds"
            rows = h if is_td else h[h[stat].notna()]
            if is_td:
                cfg = None
                base = bp.td_dispersion()
            else:
                cfg = champion(f"{group}|{stat}")
                # Distribution family and baseline fit use only seasons before the current one.
                cal = bp.oos_predictions(rows, stat, CURRENT_SEASON - 2, cfg)
                ev = bp.oos_predictions(rows, stat, CURRENT_SEASON - 1, cfg)
                fam = bp.choose_dispersion(stat, cal, ev)[1]["dist"]
                base = bp.Dispersion(fam).fit(ev.mu, ev.y)
            for wk in weeks:
                test = rows[(rows.season == CURRENT_SEASON) & (rows.week == wk)]
                cutoff = g[(g.season == CURRENT_SEASON) & (g.week == wk)].kickoff.min()
                train = rows[rows.kickoff < cutoff]
                if test.empty:
                    continue
                if is_td:
                    prob = bp.td_probability(train, test)
                    mu = -np.log(1 - np.clip(prob, 0, 0.99))
                    bc, bs = mu, np.sqrt(mu)
                else:
                    mu = bp.fit_gbm(train, stat, cfg).predict(test[bp.PLAYER_X]).clip(0)
                    bc, bs = base.params(mu)
                prop_rows.append(pd.DataFrame({
                    "game_id": test.game_id.values, "season": test.season.values, "week": test.week.values,
                    "player_id": test.player_id.values, "player": test.player_display_name.values,
                    "team": test.team.values, "position": test.position.values, "stat": label, "projection": mu,
                    "center": bc, "scale": bs, "dist": base.dist, "base_center": bc, "base_scale": bs,
                    "first_logged": str(cutoff), "last_logged": str(cutoff), "source": "backfill", "status": "pending"}))
        print(f"   backfilled {group}")
    save("games", upsert(load("games"), pd.concat(games_rows, ignore_index=True), ["game_id"]))
    save("props", upsert(load("props"), pd.concat(prop_rows, ignore_index=True), ["game_id", "player_id", "stat"]))
    st["backfilled_season"] = CURRENT_SEASON
    print(f"Learner: backfilled weeks {weeks[0]}-{weeks[-1]} of {CURRENT_SEASON}")


# ------------------------------------------------------------------------ main
def update_injury_effects(pp: pd.DataFrame):
    """Injury impact per position group and stat (core.injury), learned from every graded projection: players the week's
    injury report listed (Questionable / Doubtful / limited or no practice) against everyone else. Saved for the predictor,
    which applies it to QB and RB projections only (see bot_predictor.INJ_GROUPS)."""
    from core import injury
    import bot_compiler as bc
    import bot_predictor as bp
    try:
        g = pp[pp.actual.notna() & pp.projection.notna()].reset_index(drop=True)
        if g.empty:
            return
        inj = pd.read_csv(PROCESSED / "injuries.csv")
        f = bc.add_injury_features(g[["season", "week", "player_id"]].copy(), inj)
        g["inj_listed"] = ((f.inj_status > 0) | (f.inj_practice > 0)).values
        grp = g.position.map({p: k for k, v in bp.GROUPS.items() for p in v})
        ok = [st in bp.INJ_STATS.get(gr, ()) for gr, st in zip(grp, g.stat)]
        g = g[ok].assign(key=(grp + "|" + g.stat)[ok])
        eff = injury.learn(g, stat="key")
        injury.save(MEMORY / "injury_effect.json", eff)
        used = {k: e["effect"] for k, e in eff.items() if e["effect"]}
        print(f"Learner: injury impact learned for {len(used)} stats: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in sorted(used.items())))
    except Exception as ex:  # noqa: BLE001 - extra; never stop the learner over it
        print(f"Learner: injury impact skipped ({ex})")


def learn():
    import bot_predictor as bp

    st = state()
    last = st.get("last_retune")
    if os.environ.get("NFL_RETUNE") or not last or now_utc() - datetime.fromisoformat(last) > RETUNE_EVERY:
        p = bp.player_frame()
        save_state_and(st, lambda: retune(p[(p.played == True) & (p.career_games > 0)], st))  # noqa: E712
    if st.get("backfilled_season") != CURRENT_SEASON:
        save_state_and(st, lambda: backfill(st))
    grade(st)
    update_calibration(st, load("props"))
    update_injury_effects(load("props"))
    update_decisions(st)
    save_state(st)
    n_cal = sum(bool(c.get("active")) for c in st["calibration"].values())
    print(f"Learner: {n_cal} of {len(st['calibration'])} stat corrections passed self-test and are active; thresholds "
          f"game {st['decisions']['min_edge_game']:.3f}, prop {st['decisions']['min_edge_prop']:.3f}, "
          f"PrizePicks margin {st['decisions']['pp_margin']:.3f}")


def save_state_and(st, fn):
    fn()
    save_state(st)


def run_record():
    st = state()
    record(st)
    save_state(st)


if __name__ == "__main__":
    {"learn": learn, "record": run_record}[sys.argv[1] if len(sys.argv) > 1 else "learn"]()
