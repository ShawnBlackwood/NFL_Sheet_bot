"""Monte Carlo: simulate each player's game from the per-stat distributions, tied together by the correlation
between stats that the back-test residuals show (a big scoring night usually comes with more shots, assists,
threes...). Combos (Pts+Rebs+Asts and friends) are the sum of the simulated parts, so they carry that
correlation instead of being fitted as a separate stat. The back-test decides, per combo stat, whether the
simulation beats the direct model (lower Brier score against proxy lines) and the result is stored with the
distributions."""
import numpy as np
import pandas as pd

from config import COUNT_STATS, STATS
from core.distributions import proxy_line, quantile, score_probs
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
        if mode == "direct" or not self.draws:
            return direct
        mc = float((self.draws[stat][self.pos[ix]] > line).mean())
        return mc if mode == "simulation" else (direct + mc) / 2
