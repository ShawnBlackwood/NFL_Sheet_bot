"""Accuracy by prediction type: one row per kind of prediction a bot makes (outcome, spread, total, team total, each player-prop stat).

Every bot's "Accuracy by Type" tab has the same columns, so the report pages can read them all the same way:
  Sample          Live (graded real predictions) or Back-test
  Prediction Type Outcome, Spread, Total points / goals, Team total, Player props, ...
  Detail          the stat, segment or line ("All" first)
  Graded          how many predictions were graded
  Right %         share right (the side the bot leaned or picked, against the line or the result)
  Avg Chance %    the average chance the bot gave the side it leaned: Right % above it means the bot undersold itself
  Avg Miss        average distance between the bot's number and the final (points, goals, yards...), where it gives a number
  Miss Unit       the unit of Avg Miss
  Right means     one line on what counts as right
"""
import numpy as np
import pandas as pd

COLS = ["Sample", "Prediction Type", "Detail", "Graded", "Right %", "Avg Chance %", "Avg Miss", "Miss Unit", "Right means"]


def _s(x, n):
    if x is None:
        return pd.Series([np.nan] * n, dtype=float)
    return pd.Series(np.asarray(x, dtype=float))


def row(sample, ptype, detail, right=None, chance=None, miss=None, unit="", means=""):
    """One table row. right: 1/0/NaN per prediction; chance: the bot's chance of its side (0-1); miss: abs error per prediction."""
    n = len(right if right is not None else miss)
    r, c, m = _s(right, n), _s(chance, n), _s(miss, n)
    if right is not None and not r.notna().any() and m.notna().any():
        right = None  # nothing to call right or wrong yet (e.g. the bot matched the line every time): still report the miss
    graded = int(r.notna().sum()) if right is not None else int(m.notna().sum())
    if not graded:
        return None
    ok = r.notna() if right is not None else m.notna()
    return {"Sample": sample, "Prediction Type": ptype, "Detail": detail, "Graded": graded,
            "Right %": round(100 * float(r[ok].mean()), 1) if right is not None else np.nan,
            "Avg Chance %": round(100 * float(c[ok].mean()), 1) if c[ok].notna().any() else np.nan,
            "Avg Miss": round(float(m.mean()), 2) if m.notna().any() else np.nan,
            "Miss Unit": unit if m.notna().any() else "", "Right means": means}


def by_detail(sample, ptype, df, key, right, chance=None, miss=None, unit="", means="", order=None, all_label="All"):
    """An 'All' row then one row per value of df[key] (e.g. each stat)."""
    u = (lambda k: unit.get(k, "")) if isinstance(unit, dict) else (lambda k: unit)
    R = (lambda d: d[right]) if right else (lambda d: None)
    out = [row(sample, ptype, all_label, R(df), df[chance] if chance else None, df[miss] if miss else None,
               "mixed units" if isinstance(unit, dict) else unit, means)]
    keys = order or sorted(df[key].dropna().unique(), key=str)
    for k in keys:
        d = df[df[key] == k]
        if len(d):
            out.append(row(sample, ptype, str(k), R(d), d[chance] if chance else None, d[miss] if miss else None, u(k), means))
    return out


def lean_right(p, outcome):
    """1 if the side with chance p (of the event) matched outcome (1/0), NaN when the outcome is unknown or p is exactly 0.5."""
    p, y = np.asarray(p, dtype=float), np.asarray(outcome, dtype=float)
    out = ((p > 0.5) == (y == 1)).astype(float)
    out[np.isnan(y) | np.isnan(p) | (p == 0.5)] = np.nan
    return out


def frame(rows, note="Nothing graded yet; this tab fills in as games finish."):
    rows = [r for r in rows if r]
    return pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame({"Note": [note]})


def slip_legs(path, stat_names=None):
    """Graded picker slip legs (one row per leg: stat, right, chance) from a picker_slips file; empty frame if none."""
    import json
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["stat", "right", "conf"])
    s = pd.read_csv(p)
    s = s[s.get("status", pd.Series(dtype=str)).eq("settled") & s.get("leg_results", pd.Series(dtype=str)).notna()]
    out = []
    for legs, res in zip(s.legs, s.leg_results):
        try:
            legs = json.loads(legs)
        except (TypeError, ValueError):
            continue
        for leg, r in zip(legs, str(res).split(",")):
            if r.strip() not in ("HIT", "MISS"):
                continue
            st = leg.get("stat")
            out.append({"stat": (stat_names or {}).get(st, st), "right": float(r.strip() == "HIT"), "conf": leg.get("p")})
    return pd.DataFrame(out, columns=["stat", "right", "conf"])
