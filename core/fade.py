"""Player Under Watch: players likely to fall short of their own recent average tonight.

The question for each player and stat is simple: will tonight's number come in UNDER his average over his last N games? About half
the time it does by chance (a bit more, since a few big nights pull an average up), so a flag only means something if the matchup
pushes that chance well above the usual rate. The factors are each sport's version of:

  hot streak     his last few games are well above his season level: hot stretches tend to cool (regression to the mean)
  opponent       the opponent gives up less of this than the league does (a defence that takes his game away)
  game script    a low-scoring/slow game, or a likely blowout (starters sit late)
  role           minutes or ice time trending down; teammates coming back who will take shots and touches; returning from injury
  schedule       second night of a back-to-back, road game
  history        how he has done against this opponent before

A logistic model per stat learns the weights from past games (each feature measured before the game), is checked on the latest season
it was not trained on, and drops any factor whose weight comes out the wrong way round (more likely noise than insight). The tab says
plainly whether the factors beat the usual rate on that check."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

FLAG_MIN = 0.60     # flag a player when the model gives at least this chance of going under his recent average...
FLAG_GAIN = 0.08    # ...and at least this many points more than the usual rate for that stat
LOG_COLS = ["sport", "game_id", "date", "player", "team", "opp", "stat", "recent", "p_under", "usual", "why", "first_logged", "actual", "under"]


class Logit:
    """logit P(under) = a + w . x with an L2 penalty on w only (x standardised)."""

    def __init__(self, lam=2.0):
        self.lam = lam

    def fit(self, X, y):
        n, k = X.shape

        def f(t):
            z = t[0] + X @ t[1:]
            p = 1 / (1 + np.exp(-z))
            eps = 1e-9
            ll = -np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            g = p - y
            return ll + self.lam * np.sum(t[1:] ** 2), np.r_[g.sum(), X.T @ g + 2 * self.lam * t[1:]]
        r = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B")
        self.a, self.w = r.x[0], r.x[1:]
        return self

    def proba(self, X):
        return 1 / (1 + np.exp(-(self.a + X @ self.w)))


def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_stat(d, feats, expect, min_train=2000):
    """d: rows with season, feats, under (1/0). Returns (model, mean, sd, kept feats, check dict)."""
    d = d.dropna(subset=["under"])
    seasons = sorted(d.season.unique())
    last = seasons[-1]
    tr, te = d[d.season < last], d[d.season == last]
    if len(tr) < min_train or len(te) < 200:  # too little history to hold a season back: check on the newest 25% of games
        d = d.sort_values("date")
        cut = int(len(d) * 0.75)
        tr, te = d.iloc[:cut], d.iloc[cut:]
    kept = list(feats)
    for _ in range(len(feats) + 1):
        mu, sd = tr[kept].mean(), tr[kept].std().replace(0, 1)
        m = Logit().fit(((tr[kept] - mu) / sd).fillna(0).values, tr.under.values)
        bad = [c for c, wt in zip(kept, m.w) if expect.get(c, 0) and np.sign(wt) != expect[c] and abs(wt) > 1e-6]
        if not bad:
            break
        kept = [c for c in kept if c not in bad]
    usual = float(tr.under.mean())
    p = m.proba(((te[kept] - mu) / sd).fillna(0).values)
    flag = (p >= FLAG_MIN) & (p >= usual + FLAG_GAIN)
    check = {"train_rows": len(tr), "check_rows": len(te), "checked_on": f"season {last}" if len(te) and (te.season == last).all() else "newest games",
             "usual_under_pct": round(100 * usual, 1), "check_under_pct": round(100 * float(te.under.mean()), 1),
             "logloss_usual": round(_ll(np.full(len(te), usual), te.under.values), 4), "logloss_model": round(_ll(p, te.under.values), 4),
             "flagged": int(flag.sum()), "flagged_under_pct": round(100 * float(te.under.values[flag].mean()), 1) if flag.any() else None,
             "weights": {c: round(float(w), 3) for c, w in zip(kept, m.w)}}
    check["helped"] = check["logloss_model"] < check["logloss_usual"] and (check["flagged_under_pct"] or 0) > check["check_under_pct"]
    # the live model: every finished game
    full = d
    mu, sd = full[kept].mean(), full[kept].std().replace(0, 1)
    m = Logit().fit(((full[kept] - mu) / sd).fillna(0).values, full.under.values)
    return m, mu, sd, kept, check, float(full.under.mean())


def flag(up, m, mu, sd, kept, usual, text, top=3):
    """Upcoming rows with p_under, the call and the reasons (factors pushing toward the under, biggest first)."""
    if up.empty:
        return up
    up = up.copy()
    xs = ((up[kept] - mu) / sd).fillna(0).values
    up["p_under"] = m.proba(xs)
    up["usual"] = usual
    contrib = xs * m.w
    why = []
    for i, r in enumerate(up.itertuples(index=False)):
        r = pd.Series(r._asdict())
        words = [text[kept[j]](r) for j in np.argsort(-contrib[i]) if contrib[i][j] > 0.05 and kept[j] in text]
        why.append("; ".join([w for w in words if w][:top]))
    up["why"] = why
    up["call"] = np.where((up.p_under >= FLAG_MIN) & (up.p_under >= usual + FLAG_GAIN), "Under watch", "")
    return up


def tab_rows(flagged, checks, sport, window, label, record=(), max_rows=40):
    """Rows for the Player Watch tab: flagged players first (by chance), then how each stat's model did on its check."""
    rows = []
    f = flagged[flagged.call == "Under watch"].sort_values("p_under", ascending=False).head(max_rows) if len(flagged) else flagged
    for r in f.itertuples(index=False):
        rows.append({"Section": "Under watch", "Tip (CT)": r.tip, "Player": r.player, "Team": r.team, "Opp": r.opp, "Stat": label[r.stat],
                     f"Last {window} avg": round(float(r.recent), 1), "Last 5 avg": round(float(r.last5), 1) if r.last5 == r.last5 else None,
                     "Under chance %": round(100 * r.p_under, 1), "Usual %": round(100 * r.usual, 1), "Why": r.why})
    if not rows:
        rows.append({"Section": "Under watch", "Player": "No player clears the bar for the upcoming games."})
    rows += list(record)
    for stat, c in checks.items():
        verdict = ("factors helped" if c["helped"] else "factors did not beat the usual rate: treat flags as a watch list only")
        rows.append({"Section": "How it learned", "Player": f"{label[stat]}: checked on {c['checked_on']} ({c['check_rows']} player-games)",
                     "Stat": label[stat], "Under chance %": c["flagged_under_pct"], "Usual %": c["check_under_pct"],
                     "Why": f"{verdict}; flagged {c['flagged']}, of which {c['flagged_under_pct']}% went under vs {c['check_under_pct']}% of all "
                            f"(log loss {c['logloss_model']} vs {c['logloss_usual']}); weights "
                            + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(c["weights"].items(), key=lambda kv: -abs(kv[1])))})
    rows.append({"Section": "How it learned", "Player": f"Under watch: at least {100 * FLAG_MIN:.0f}% to finish below his last-{window}-game average, "
                 f"and {100 * FLAG_GAIN:.0f}+ points above the usual rate", "Why": "Usual % is how often any player finished under his own "
                 f"last-{window} average. Use a flag for an Under on a line at or near that average; check the app's line first."})
    return pd.DataFrame(rows)


def log_and_grade(path, sport, flagged, finished, stamp):
    """Remember each flag (first time seen); grade from finished {(game_id, player, stat): actual}. Returns record rows."""
    from pathlib import Path
    path = Path(path)
    log = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=LOG_COLS)
    f = flagged[flagged.call == "Under watch"] if len(flagged) else flagged
    have = set(zip(log.game_id.astype(str), log.player, log.stat))
    new = [{"sport": sport, "game_id": str(r.game_id), "date": r.date, "player": r.player, "team": r.team, "opp": r.opp, "stat": r.stat,
            "recent": r.recent, "p_under": r.p_under, "usual": r.usual, "why": r.why, "first_logged": stamp}
           for r in f.itertuples(index=False) if (str(r.game_id), r.player, r.stat) not in have]
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    for i, r in log[log.under.isna()].iterrows():
        a = finished.get((str(r.game_id), r.player, r.stat))
        if a is not None and a == a:
            log.loc[i, ["actual", "under"]] = [a, float(a < r.recent)]
    log.to_csv(path, index=False, compression="gzip")
    g = log[log.under.notna()]
    if g.empty:
        return [{"Section": "Record", "Player": "No flags graded yet: the record fills in as games finish."}]
    return [{"Section": "Record", "Player": f"{len(g)} flags graded", "Under chance %": round(100 * g.p_under.astype(float).mean(), 1),
             "Usual %": round(100 * g.usual.astype(float).mean(), 1),
             "Why": f"went under {100 * g.under.astype(float).mean():.1f}% of the time (said {100 * g.p_under.astype(float).mean():.1f}%, "
                    f"usual {100 * g.usual.astype(float).mean():.1f}%)"}]
