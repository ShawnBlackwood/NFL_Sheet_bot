"""Calibration learner: graded results tell each bot how far to trust its own chances, per kind of prediction.

For every kind (a game outcome, a spread pick, a total, a stat...) the bot's chance p is stretched or shrunk on the log-odds scale:
    p_learned = sigmoid(a * logit(p))
a < 1: that kind has been over-confident (its 70% calls came true less than 70% of the time), so its chances are pulled toward 50%.
a > 1: under-confident, so they are pushed out. a is fitted by log loss on every graded (p, result) pair, pulled toward 1 until
there are PRIOR_N graded, and kept within [A_MIN, A_MAX]. The bot logs its raw chance and learns from that, then shows and bets
on the learned one, so the correction never feeds on itself.

learn() fits and saves every kind to a JSON file in the bot's memory; load() and apply() use it on the next run; tab() is the
'Learning' sheet tab."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRIOR_N = 200          # graded predictions that count as much as "no correction"
MIN_N = 30             # fewer than this: no correction at all
A_MIN, A_MAX = 0.5, 1.5
GRID = np.round(np.arange(0.30, 2.01, 0.02), 2)


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def _ll(p, y):
    p = np.clip(p, 0.01, 0.99)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(p, y) -> dict:
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)}).dropna()
    d = d[d.y.isin([0, 1])]
    n = len(d)
    if n < MIN_N:
        return {"n": n, "a_hat": None, "a": 1.0}
    z, y = _logit(d.p), d.y.values
    losses = [_ll(1 / (1 + np.exp(-a * z)), y) for a in GRID]
    a_hat = float(GRID[int(np.argmin(losses))])
    a = float(np.clip((a_hat * n + 1.0 * PRIOR_N) / (n + PRIOR_N), A_MIN, A_MAX))
    side = np.where(d.p >= 0.5, d.p, 1 - d.p)
    right = np.where(d.p >= 0.5, y, 1 - y)
    return {"n": n, "a_hat": a_hat, "a": round(a, 3), "said": round(float(side.mean()), 4), "came_true": round(float(right.mean()), 4),
            "ll_raw": round(_ll(d.p.values, y), 4), "ll_learned": round(_ll(1 / (1 + np.exp(-a * z)), y), 4)}


def learn(path, groups: dict) -> dict:
    """groups: {kind: (chances, results 1/0)}. Saves and returns {kind: fit}."""
    out = {k: fit(p, y) for k, (p, y) in groups.items()}
    Path(path).write_text(json.dumps(out, indent=1))
    return out


def load(path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def apply(p, cal: dict, kind: str):
    """The learned chance(s) for kind; unchanged when nothing has been learned for it."""
    a = (cal.get(kind) or {}).get("a", 1.0)
    if a == 1.0:
        return p
    out = 1 / (1 + np.exp(-a * _logit(p)))
    return float(out) if np.ndim(out) == 0 else out


def tab(cal: dict, extra_rows=()) -> pd.DataFrame:
    """The 'Learning' tab: what the graded record has taught the bot, kind by kind."""
    rows = []
    for k, f in cal.items():
        a = f.get("a", 1.0)
        rows.append({"Learned from": "Graded predictions", "Kind": k, "Graded": f.get("n", 0),
                     "Bot said %": round(100 * f["said"], 1) if f.get("said") is not None else np.nan,
                     "Came true %": round(100 * f["came_true"], 1) if f.get("came_true") is not None else np.nan,
                     "Setting": "confidence scale", "Value": a,
                     "Effect": ("not enough graded yet (needs %d)" % MIN_N) if f.get("a_hat") is None else
                               "chances pulled toward 50% (was over-confident)" if a < 0.99 else
                               "chances pushed out (was under-confident)" if a > 1.01 else "no change"})
    rows += list(extra_rows)
    if not rows:
        return pd.DataFrame({"Note": ["Nothing graded yet; this tab shows what the bot learns as its predictions are graded."]})
    return pd.DataFrame(rows)


def weight_row(kind, path, label="Market weight") -> dict:
    """A Learning-tab row for a market weight JSON written by core.market.weight."""
    try:
        f = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {"Learned from": "Graded prices", "Kind": kind, "Graded": 0, "Setting": label, "Value": np.nan,
                "Effect": "not learned yet: the cautious default is used"}
    return {"Learned from": "Graded prices", "Kind": kind, "Graded": f.get("n", 0), "Setting": label, "Value": round(f.get("w", np.nan), 3),
            "Effect": "0 = trust the market price, 1 = trust the bot; pulled toward the default until there is history"}
