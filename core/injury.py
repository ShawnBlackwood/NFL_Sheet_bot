"""Injury impact ("impedance") on player props, learned from results.

A player on the injury report who still plays (Questionable, Day-To-Day, Doubtful, a limited week of practice) tends to come in
under what his recent form says. How much depends on the stat, so it is learned per stat from graded games: the average of
actual / projection for listed players against the same ratio for everyone else, pulled toward zero by PRIOR (a few listed
games say little), and capped. Until a stat has MIN_N graded listed games its impact stays 0.

The effect is applied to the projection of listed players only, so everyone else's numbers do not move. The applied factor is
logged with each prediction and divided back out when learning, so the bot always learns from its unadjusted projection.
Dec 4, 2026: the user asked for an injury "impedance percentage" on player props (e.g. a QB playing through a foot injury or
in a cast)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LISTED_WORDS = ("questionable", "day-to-day", "day to day", "doubtful", "probable", "game time", "gtd", "limited")
PRIOR = 40       # listed games' worth of pull toward "no effect"
MIN_N = 20       # listed graded games before a stat's impact is used
LO, HI = -0.30, 0.10


def is_listed(status) -> bool:
    s = str(status or "").lower()
    return any(w in s for w in LISTED_WORDS)


def learn(df: pd.DataFrame, stat="stat", actual="actual", projection="projection", listed="inj_listed", factor="inj_factor") -> dict:
    """{stat: {"n_listed", "n", "raw", "effect"}} from graded rows. `projection` / `factor` is the unadjusted projection."""
    out = {}
    if df is None or not len(df) or listed not in df:
        return out
    d = df[df[actual].notna() & df[projection].notna()].copy()
    f = d[factor].astype(float).fillna(1.0) if factor in d else 1.0
    d["base"] = d[projection].astype(float) / f
    d = d[d.base > 0.3]
    d["rr"] = d[actual].astype(float) / d.base
    d["l"] = d[listed].fillna(False).astype(bool)
    for s, g in d.groupby(stat):
        lst, rest = g[g.l], g[~g.l]
        if len(rest) < 50 or rest.rr.mean() <= 0:
            continue
        raw = float(lst.rr.mean() / rest.rr.mean() - 1) if len(lst) else 0.0
        eff = raw * len(lst) / (len(lst) + PRIOR) if len(lst) >= MIN_N else 0.0
        out[str(s)] = {"n_listed": int(len(lst)), "n": int(len(g)), "raw": round(raw, 4), "effect": round(float(np.clip(eff, LO, HI)), 4)}
    return out


def save(path: Path, effects: dict):
    Path(path).write_text(json.dumps(effects, indent=1))


def load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def factor(effects: dict, stat: str, listed: bool) -> float:
    return 1.0 + float(effects.get(str(stat), {}).get("effect", 0.0)) if listed else 1.0


def rows(effects: dict, label=lambda s: s) -> list:
    """Learning-tab rows: one per stat with listed games."""
    return [{"Section": "Injury impact", "Item": label(s), "Listed games": e["n_listed"], "Graded": e["n"],
             "Raw gap %": round(100 * e["raw"], 1), "Impact used %": round(100 * e["effect"], 1),
             "Note": "used" if e["effect"] else f"not used yet (needs {MIN_N}+ listed games)"} for s, e in sorted(effects.items())
            if e["n_listed"]]
