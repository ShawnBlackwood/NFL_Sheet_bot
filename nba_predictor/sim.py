"""Monte Carlo: simulate each player's game from the per-stat distributions, tied together by the correlation
between stats that the back-test residuals show (a big scoring night usually comes with more shots, assists,
threes...). Combos (Pts+Rebs+Asts and friends) are the sum of the simulated parts, so they carry that
correlation instead of being fitted as a separate stat. The back-test decides, per combo stat, whether the
simulation beats the direct model (lower Brier score against proxy lines) and the result is stored with the
distributions."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import COUNT_STATS, STATS
from core.distributions import proxy_line, quantile, score_probs
from core.market import logit, sigmoid
from model import baseline

BASE = ["pts", "reb", "ast", "tpm", "stl", "blk", "tov"]
SUMS = {"pra": ("pts", "reb", "ast"), "pr": ("pts", "reb"), "pa": ("pts", "ast"), "ra": ("reb", "ast"),
        "stocks": ("stl", "blk")}
N_SIMS = 4000


def residual_corr(rows, dists) -> np.ndarray:
    """Correlation of the base stats' out-of-sample errors on the calibration season."""
    held = dists["_held"]
    res = pd.DataFrame({s: rows.loc[held[s]["cal_ix"], s].values - held[s]["cal_mu"] for s in BASE})
    c = res.corr().fillna(0).values
    w, v = np.linalg.eigh(c)  # nearest positive-definite matrix
    c = (v * np.clip(w, 1e-3, None)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def simulate(mu: dict, dists, corr, n=N_SIMS, seed=11) -> dict:
    """{stat: (rows, n) draws} for the base stats and their sums; mu = {stat: projected mean per row}."""
    rng = np.random.default_rng(seed)
    rows = len(next(iter(mu.values())))
    z = rng.standard_normal((rows, n, len(BASE))) @ np.linalg.cholesky(corr).T
    out = {}
    for i, s in enumerate(BASE):
        disp = dists[s][0]
        center, scale = disp.params(mu[s])
        v = quantile(disp.dist, center[:, None], scale[:, None], z[:, :, i])
        out[s] = np.rint(v) if s in COUNT_STATS else v
    for s, parts in SUMS.items():
        out[s] = sum(out[p] for p in parts)
    return out


def mc_over_prob(draws, stat, line) -> np.ndarray:
    return (draws[stat] > np.asarray(line, float)[:, None]).mean(axis=1)


def backtest(rows, report, dists):
    """Compare each combo's direct distribution with the simulated sum on the held-out season; store the verdict."""
    held = dists["_held"]
    corr = residual_corr(rows, dists)
    ix = held["pts"]["ev_ix"]
    ev = rows.loc[ix]
    mu = {s: held[s]["ev_mu"] for s in BASE}
    draws = simulate(mu, dists, corr)
    use_mc, out = {}, []
    for s in SUMS:
        line = proxy_line(baseline(ev, s))
        hit = (ev[s].values > line).astype(float)
        p_direct = np.clip(dists[s][0].prob_over(held[s]["ev_mu"], line), 0.02, 0.98)
        p_mc = np.clip(mc_over_prob(draws, s, line), 0.02, 0.98)
        bd, bm = score_probs(p_direct, hit)["brier"], score_probs(p_mc, hit)["brier"]
        ensemble = np.clip((p_direct + p_mc) / 2, 0.02, 0.98)
        be = score_probs(ensemble, hit)["brier"]
        pick = min((bd, "direct"), (bm, "simulation"), (be, "average of both"))[1]
        use_mc[s] = pick
        out.append({"Stat": STATS[s], "Direct Brier": round(bd, 4), "Simulation Brier": round(bm, 4),
                    "Average Brier": round(be, 4), "Coin-flip Brier": round(score_probs(p_direct, hit)["brier_coinflip"], 4),
                    "Used": pick})
    dists["_mc"], dists["_corr"] = use_mc, corr
    fit_calibration(rows, dists)
    return pd.DataFrame(out)


class Chances:
    """P(over a line) for every upcoming player row: the direct distribution, or for combos the simulated sum
    (or the average of both) wherever the back-test said that scored better."""

    def __init__(self, proj, dists, n=2000):
        from core.distributions import over_prob
        self.proj, self.dists, self.over_prob = proj, dists, over_prob
        self.pos = {ix: i for i, ix in enumerate(proj.index)}
        self.mode = dists.get("_mc", {})
        self.draws = (simulate({s: proj[s].values for s in BASE}, dists, dists["_corr"], n)
                      if self.mode and "_corr" in dists and len(proj) else {})

    def over(self, ix, stat, line) -> float:
        r = self.proj.loc[ix]
        direct = float(self.over_prob(r[f"{stat}_dist"], r[f"{stat}_center"], r[f"{stat}_scale"], line))
        mode = self.mode.get(stat, "direct")
        p = direct
        if mode != "direct" and self.draws:
            mc = float((self.draws[stat][self.pos[ix]] > line).mean())
            p = mc if mode == "simulation" else (direct + mc) / 2
        ab = self.dists.get("_cal", {}).get(stat)
        if ab is None:
            return p
        return float(sigmoid(ab[0] + ab[1] * logit(p)))  # calibrated: symmetric, so Under = 1 - Over


def fit_calibration(rows, dists):
    """Platt-style calibration of P(over), per stat: logit(p_calibrated) = a + b * logit(p), with b kept in [0.7, 1.3] and a
    in [-0.4, 0.4] so it can only nudge a probability, never rewrite it (an isotonic fit extrapolated to 0.98 from a handful of
    points in testing, so it was rejected).

    Fitted on the calibration season over a ladder of lines (the nearest .5 to the projection and one rung either side, the way a
    book posts them) and scored on the evaluation season. It is symmetric: Under is 1 - Over, so it cannot favour a side."""
    held, cal, before, after = dists["_held"], {}, [], []

    def ladder(stat, which):
        h = held[stat]
        mu, y_rows = h[f"{which}_mu"], rows.loc[h[f"{which}_ix"], stat].values
        ps, ys = [], []
        for k in (-1, 0, 1):
            ln = np.maximum(np.floor(mu) + 0.5 + k, 0.5)
            keep = y_rows != ln
            ps.append(dists[stat][0].prob_over(mu, ln)[keep])
            ys.append((y_rows[keep] > ln[keep]).astype(float))
        return np.concatenate(ps), np.concatenate(ys)

    for stat in STATS:
        pc, yc = ladder(stat, "cal")
        pe, ye = ladder(stat, "ev")
        m = LogisticRegression(C=50.0).fit(logit(pc)[:, None], yc)
        a, b = float(np.clip(m.intercept_[0], -0.4, 0.4)), float(np.clip(m.coef_[0][0], 0.7, 1.3))
        cal[stat] = (a, b)
        before.append(float(np.mean((pe - ye) ** 2)))
        after.append(float(np.mean((sigmoid(a + b * logit(pe)) - ye) ** 2)))
    dists["_cal"] = cal
    dists.pop("_iso", None)
    dists["_cal_gain_pct"] = float(100 * (np.mean(before) - np.mean(after)) / np.mean(before))
    return dists["_cal_gain_pct"]
