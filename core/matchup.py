"""Play style vs the defence that faces it: how much a team's opponents of one kind (a role, or a style of team) have done
against it, measured against their own usual numbers, before the game being predicted.

For each finished player-game: surprise = (stat per minute - his usual stat per minute) x his usual minutes, i.e. how far he
ran above or below his normal output at his normal workload. Averaged per opponent, role and day, then smoothed over the
opponent's earlier days (an exponentially weighted mean that only looks back), so 'MIA holds bigs to -1.8 rebounds' on a
date uses only games before that date. Upcoming games take the latest value. Shrunk toward zero until the defence has faced
that role a few times.
"""
import numpy as np
import pandas as pd


def defence_vs_role(p, stats, role, played, minutes="min", form_min="form_min", form=lambda s: f"form_{s}", halflife=10, prior=8,
                    min_minutes=10):
    """p: player-game rows with date, opp, the stats, their usual (form) values and minutes. role: Series of role labels.
    Returns a DataFrame (same index) with one column per stat: dvr_<stat>."""
    d = pd.DataFrame({"date": pd.to_datetime(p.date), "opp": p.opp, "role": role}, index=p.index)
    ok = played & (p[minutes] >= min_minutes) & (p[form_min] >= min_minutes)
    for s in stats:
        rate = p[s] / p[minutes].where(p[minutes] > 0)
        usual = p[form(s)] / p[form_min].where(p[form_min] > 0)
        d[s] = ((rate - usual) * p[form_min]).where(ok)
    day = d[ok].groupby(["opp", "role", "date"])[stats].agg(["sum", "count"])
    out = pd.DataFrame(index=p.index)
    for s in stats:
        g = day[s].reset_index().sort_values("date")
        # prior-only weighted sums over earlier days, per defence and role
        res = []
        for _, x in g.groupby(["opp", "role"], sort=False):
            a = 0.5 ** (1 / halflife)
            sm, n = 0.0, 0.0
            vals = []
            for sv, cv in zip(x["sum"].values, x["count"].values):
                vals.append(sm / (n + prior) if n else 0.0)  # what was known before this day
                sm, n = a * sm + sv, a * n + cv
            x = x.assign(val=vals, after=np.r_[vals[1:], sm / (n + prior)] if len(vals) else [])
            res.append(x)
        g = pd.concat(res) if res else g.assign(val=[], after=[])
        # every row (played or upcoming) takes the latest value strictly before its date
        q = d[["date", "opp", "role"]].reset_index().sort_values("date")
        g2 = g[["opp", "role", "date", "after"]].sort_values("date")
        m = pd.merge_asof(q, g2, on="date", by=["opp", "role"], allow_exact_matches=False, direction="backward")
        out[f"dvr_{s}"] = m.set_index("index")["after"].reindex(p.index).fillna(0.0)
    return out
