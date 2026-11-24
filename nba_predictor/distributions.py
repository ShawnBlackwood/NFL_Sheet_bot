"""Outcome distributions: turn a projected average into P(over any line).

Copied from nfl_predictor/bot_predictor.py so the prototype stands alone; both sports will import one
shared copy once the common core is extracted.
  normal      spread grows linearly with the projection
  sqrtnormal  normal on the square-root scale (right-skewed stats such as points)
  poisson     for low counts (threes, steals, blocks, turnovers)
"""
import math

import numpy as np
from sklearn.linear_model import LinearRegression

SQRT2 = math.sqrt(2)


def norm_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / SQRT2))


def poisson_sf(k, mu):
    k, mu = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(mu, dtype=float))
    out = np.empty(k.shape)
    for i, (kk, m) in enumerate(zip(k.ravel(), mu.ravel())):
        m = max(m, 1e-9)
        out.ravel()[i] = 1 - sum(math.exp(-m) * m ** j / math.factorial(j) for j in range(int(kk) + 1))
    return out


def over_prob(dist, center, scale, line):
    line = np.asarray(line, dtype=float)
    if dist == "poisson":
        return poisson_sf(np.floor(line), center)
    if dist == "sqrtnormal":
        return 1 - norm_cdf((np.sqrt(np.maximum(line, 0)) - center) / scale)
    return 1 - norm_cdf((line - center) / scale)


def quantile(dist, center, scale, z):
    center, scale = np.asarray(center, float), np.asarray(scale, float)
    if dist == "sqrtnormal":
        return np.maximum(center + z * scale, 0) ** 2
    if dist == "poisson":
        return np.maximum(center + z * np.sqrt(center), 0)
    return np.maximum(center + z * scale, 0)


class Dispersion:
    def __init__(self, dist):
        self.dist = dist

    def fit(self, mu, y):
        mu, y = np.asarray(mu, float).clip(0), np.asarray(y, float).clip(0)
        x, t = (np.sqrt(mu), np.sqrt(y)) if self.dist == "sqrtnormal" else (mu, y)
        lr = LinearRegression().fit(x.reshape(-1, 1), t)
        self.a, self.b = (float(lr.intercept_), float(lr.coef_[0])) if self.dist != "poisson" else (0.0, 1.0)
        absr = np.abs(t - (self.a + self.b * x)) * math.sqrt(math.pi / 2)
        sl = LinearRegression().fit(x.reshape(-1, 1), absr)
        self.c, self.d = float(sl.intercept_), float(sl.coef_[0])
        self.floor = max(float(np.percentile(absr, 10)), 0.05 if self.dist == "sqrtnormal" else 0.3)
        return self

    def params(self, mu):
        mu = np.asarray(mu, float).clip(0)
        x = np.sqrt(mu) if self.dist == "sqrtnormal" else mu
        return np.maximum(self.a + self.b * x, 0), np.maximum(self.c + self.d * x, self.floor)

    def prob_over(self, mu, line):
        center, scale = self.params(mu)
        return over_prob(self.dist, center, scale, line)


def proxy_line(form):
    """Stand-in for a sportsbook line in back-tests: the recent average rounded down to .5."""
    return np.floor(np.nan_to_num(np.asarray(form, float), nan=0)) + 0.5


def score_probs(p, hit):
    p = np.asarray(p, float)
    conf = np.maximum(p, 1 - p) >= 0.58
    return {"brier": float(np.mean((p - hit) ** 2)), "brier_coinflip": float(np.mean((0.5 - hit) ** 2)),
            "confident_picks": int(conf.sum()),
            "confident_hit_rate": float(np.mean((p[conf] > 0.5) == (hit[conf] == 1))) if conf.any() else None}


def choose_dispersion(is_count, cal_mu, cal_y, ev_mu, ev_y, ev_form):
    """Fit each candidate on the earlier season's out-of-sample predictions and keep the best-scoring one."""
    names = ["normal", "sqrtnormal"] + (["poisson"] if is_count else [])
    line = proxy_line(ev_form)
    hit = (np.asarray(ev_y) > line).astype(float)
    best = None
    for n in names:
        p = np.clip(Dispersion(n).fit(cal_mu, cal_y).prob_over(ev_mu, line), 0.02, 0.98)
        ll = float(-np.mean(hit * np.log(p) + (1 - hit) * np.log(1 - p)))
        if best is None or ll < best[1]:
            best = (n, ll, p)
    return Dispersion(best[0]).fit(cal_mu, cal_y), {"dist": best[0], **score_probs(best[2], hit)}
