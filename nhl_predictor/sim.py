"""Monte Carlo: simulate each skater's game from the per-stat distributions, tied together by the correlation
between stats that the back-test residuals show (a goal usually comes with shots; assists with goals). Points are
goals + assists, so a simulated sum can price a Points line instead of a separately fitted distribution; the back-test
decides, per stat, whether the simulation, the direct model, or their average scored best (Brier, lower is better)."""
import numpy as np
import pandas as pd

from config import STATS
from core.distributions import proxy_line, quantile, score_probs
from model import baseline

BASE = ["goals", "ast", "sog", "hits", "blk"]
SUMS = {"pts": ("goals", "ast")}
N_SIMS = 3000


def residual_corr(rows, dists) -> np.ndarray:
    held = dists["_held"]
    ix = set(held[BASE[0]]["cal_ix"])
    for s in BASE:
        ix &= set(held[s]["cal_ix"])
    ix = sorted(ix)
    res = pd.DataFrame({s: [rows.loc[i, s] for i in ix] - pd.Series(held[s]["cal_mu"], index=held[s]["cal_ix"]).loc[ix].values
                        for s in BASE})
    c = res.corr().fillna(0).values
    w, v = np.linalg.eigh(c)
    c = (v * np.clip(w, 1e-3, None)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def simulate(mu: dict, dists, corr, n=N_SIMS, seed=11) -> dict:
    rng = np.random.default_rng(seed)
    rows = len(next(iter(mu.values())))
    z = rng.standard_normal((rows, n, len(BASE))) @ np.linalg.cholesky(corr).T
    out = {}
    for i, s in enumerate(BASE):
        disp = dists[s][0]
        center, scale = disp.params(np.nan_to_num(mu[s]))
        out[s] = np.rint(quantile(disp.dist, center[:, None], scale[:, None], z[:, :, i]))
    for s, parts in SUMS.items():
        out[s] = sum(out[p] for p in parts)
    return out


def mc_over_prob(draws, stat, line) -> np.ndarray:
    return (draws[stat] > np.asarray(line, float)[:, None]).mean(axis=1)


def backtest(rows, dists):
    held = dists["_held"]
    corr = residual_corr(rows, dists)
    ix = sorted(set.intersection(*[set(held[s]["ev_ix"]) for s in BASE + list(SUMS)]))[:6000]
    ev = rows.loc[ix]
    mu = {s: pd.Series(held[s]["ev_mu"], index=held[s]["ev_ix"]).loc[ix].values for s in BASE}
    draws = simulate(mu, dists, corr)
    use, out = {}, []
    for s in SUMS:
        mu_s = pd.Series(held[s]["ev_mu"], index=held[s]["ev_ix"]).loc[ix].values
        line = proxy_line(baseline(ev, s))
        hit = (ev[s].values > line).astype(float)
        p_direct = np.clip(dists[s][0].prob_over(mu_s, line), 0.02, 0.98)
        p_mc = np.clip(mc_over_prob(draws, s, line), 0.02, 0.98)
        bd, bm = score_probs(p_direct, hit)["brier"], score_probs(p_mc, hit)["brier"]
        be = score_probs((p_direct + p_mc) / 2, hit)["brier"]
        pick = min((bd, "direct"), (bm, "simulation"), (be, "average of both"))[1]
        use[s] = pick
        out.append({"Stat": STATS[s], "Direct Brier": round(bd, 4), "Simulation Brier": round(bm, 4),
                    "Average Brier": round(be, 4), "Coin-flip Brier": round(score_probs(p_direct, hit)["brier_coinflip"], 4),
                    "Used": pick})
    dists["_mc"], dists["_corr"] = use, corr
    return pd.DataFrame(out)


class Chances:
    """P(over a line) for each upcoming player row: the direct distribution, or for Points the simulated sum / average."""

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
        if mode == "direct" or not self.draws:
            return direct
        mc = float((self.draws[stat][self.pos[ix]] > line).mean())
        return mc if mode == "simulation" else (direct + mc) / 2
