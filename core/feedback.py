"""What the graded results tell the Picker, so it picks and stakes better over time.

The learner / reporter side grades every logged projection and every settled slip. This module turns that record into a small
JSON file (`picker_feedback.json` in each sport's memory) that the Picker reads before it scores legs and sizes stakes:

  legs   per (stat, side): how often the bot's chance actually came true. The gap, shrunk toward zero while there is little
         data, nudges that group's leg chances; a group that has clearly run well under its chance (enough graded picks) is
         "muted" and kept out of new slips until it recovers.
  tiers  per risk tier (Green / Yellow / Red): how often settled slips really returned a profit against what the bot predicted.
         A tier that under-delivers is staked less, one that over-delivers a little more (bounded 0.5x - 1.5x)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

K_SHRINK = 80      # graded picks that count as much as "no information"
MUTE_N = 100       # graded picks before a group can be muted
MUTE_GAP = 0.06    # realised hit rate this far under the predicted chance mutes the group
TIER_K = 30        # settled slips that count as much as "no information"


def leg_feedback(df: pd.DataFrame, stat_col, side_col, p_col, y_col) -> dict:
    """df: one row per graded pick with the bot's chance for the side it took (p_col) and 1 / 0 for hit / miss (y_col)."""
    d = df[df[y_col].isin([0, 1]) & df[p_col].notna()]
    out = {}
    for (stat, side), g in d.groupby([stat_col, side_col]):
        n, pred, real = len(g), float(g[p_col].mean()), float(g[y_col].mean())
        adj = (real - pred) * n / (n + K_SHRINK)
        out[f"{stat}|{side}"] = {"n": n, "pred": round(pred, 4), "real": round(real, 4), "adj": round(adj, 4),
                                 "muted": bool(n >= MUTE_N and real < pred - MUTE_GAP)}
    return out


def tier_feedback(slips: pd.DataFrame) -> dict:
    """Settled slips: realised profit rate vs the p_profit the bot predicted when it built them, per risk tier."""
    if slips is None or not len(slips) or "status" not in slips:
        return {}
    d = slips[(slips.status == "settled") & slips.p_profit.notna() & slips.pp_stake.notna() & (slips.pp_stake > 0)]
    out = {}
    for tier, g in d.groupby("risk"):
        n, pred = len(g), float(g.p_profit.astype(float).mean())
        real = float((g.pp_payout.astype(float) > g.pp_stake.astype(float)).mean())
        scale = 1 + ((real - pred) / max(pred, 0.05)) * n / (n + TIER_K)
        out[str(tier)] = {"n": n, "pred": round(pred, 4), "real": round(real, 4), "scale": round(float(np.clip(scale, 0.5, 1.5)), 3)}
    return out


def save(path: Path, legs: dict, tiers: dict):
    Path(path).write_text(json.dumps({"legs": legs, "tiers": tiers}, indent=1))


def load(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text())
        return {"legs": d.get("legs", {}), "tiers": d.get("tiers", {})}
    except (OSError, ValueError):
        return {"legs": {}, "tiers": {}}


def adjust_leg(p: float, stat: str, side: str, fb: dict):
    """(adjusted chance for the side taken, muted?) for a leg."""
    g = fb.get("legs", {}).get(f"{stat}|{side}")
    if not g:
        return p, False
    return float(np.clip(p + g["adj"], 0.01, 0.99)), bool(g["muted"])


def learned_over(p_over: float, stat: str, fb: dict) -> float:
    """The chance of the over after the graded record's correction for the side the bot leans (the side its feedback was learned on)."""
    side = "OVER" if p_over >= 0.5 else "UNDER"
    p = adjust_leg(max(p_over, 1 - p_over), stat, side, fb)[0]
    return p if side == "OVER" else 1 - p


def tier_scales(fb: dict) -> dict:
    return {t: v["scale"] for t, v in fb.get("tiers", {}).items()}


def tab(fb: dict) -> pd.DataFrame:
    """The 'Picker Feedback' tab: what the reporter side has told the Picker so far."""
    rows = []
    for key, g in sorted(fb.get("legs", {}).items()):
        stat, side = key.split("|")
        rows.append({"Section": "Leg chances", "Group": f"{stat} {side}", "Graded": g["n"], "Bot said %": round(100 * g["pred"], 1),
                     "Actually hit %": round(100 * g["real"], 1), "Adjustment (pts)": round(100 * g["adj"], 2),
                     "Effect": "MUTED: kept out of new slips" if g["muted"] else
                               ("chances nudged " + ("up" if g["adj"] > 0 else "down")) if abs(g["adj"]) >= 0.005 else "no change"})
    for tier, t in sorted(fb.get("tiers", {}).items()):
        rows.append({"Section": "Slip tiers", "Group": tier, "Graded": t["n"], "Bot said %": round(100 * t["pred"], 1),
                     "Actually hit %": round(100 * t["real"], 1), "Adjustment (pts)": np.nan,
                     "Effect": f"stakes x{t['scale']:.2f}"})
    if not rows:
        return pd.DataFrame({"Note": ["Nothing graded yet. As picks and slips are graded, this tab shows what the bot has learned about "
                                      "each stat and side and how the Picker uses it (nudging chances, muting groups that keep "
                                      "under-delivering, scaling stakes by tier)."]})
    return pd.DataFrame(rows)
