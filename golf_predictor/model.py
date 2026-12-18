"""Skill: strokes per round against the field, adjusted for how hard each round played. Every round's score is split into the
player's skill plus that event-round's difficulty, solved by alternating averages (a fixed-effects fit). Recent rounds count more,
and every player's record starts with PRIOR_ROUNDS rounds at UNKNOWN_SKILL, so a newcomer is assumed a little below the field until
he shows otherwise. Negative skill = better than the field.

Tournament: every round is the player's skill plus normal noise (ROUND_SD). Two rounds, cut to the top CUT_SIZE and ties, two more
rounds; SIMS runs give win / top 5 / top 10 / top 20 / make-cut chances, and 72-hole head-to-heads (books' rule: a player who misses
the cut loses to one who makes it; equal scores push)."""
import numpy as np
import pandas as pd

from config import CUT_SIZE, HALF_LIFE_ROUNDS_DAYS, PRIOR_ROUNDS, ROUND_SD, SIMS, UNKNOWN_SKILL

PICK_MIN = 0.55


def skills(rounds, asof, iters=6):
    """{player: (skill, rounds counted)} from rounds of events that started before `asof`."""
    d = rounds[pd.to_datetime(rounds.start, utc=True) < asof].copy()
    if not len(d):
        return {}
    age = (asof - pd.to_datetime(d.start, utc=True)).dt.days.values
    d["w"] = 0.5 ** (age / HALF_LIFE_ROUNDS_DAYS)
    d["er"] = d.event_id.astype(str) + ":" + d["round"].astype(str)
    sk = pd.Series(0.0, index=pd.Index(d.player.unique()))
    for _ in range(iters):
        d["res"] = d.strokes - d.player.map(sk)
        diff = d.groupby("er").res.mean()
        d["rel"] = d.strokes - d.er.map(diff)
        g = d.assign(wr=d.w * d.rel).groupby("player")[["wr", "w"]].sum()
        sk = (g.wr + PRIOR_ROUNDS * UNKNOWN_SKILL) / (g.w + PRIOR_ROUNDS)
    n = d.groupby("player").size()
    return {p: (float(sk[p]), int(n[p])) for p in sk.index}


def simulate(field, sk, sims=SIMS, seed=1):
    """Chances for every player in `field` (names)."""
    rng = np.random.default_rng(seed)
    mu = np.array([sk.get(p, (UNKNOWN_SKILL, 0))[0] for p in field])
    n = len(mu)
    sc = mu[None, :, None] + ROUND_SD * rng.standard_normal((sims, n, 4))
    two = sc[:, :, :2].sum(2)
    kth = np.sort(two, axis=1)[:, min(CUT_SIZE, n) - 1][:, None] if n > CUT_SIZE else np.full((sims, 1), np.inf)
    made = two <= kth + 1e-9
    total = np.where(made, sc.sum(2), np.inf)
    # finishing place: rank by total with a random tiebreak (a playoff for the win; dead heats for places are rare at this resolution)
    order = np.lexsort((rng.random((sims, n)), total), axis=1)
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(1, n + 1)[None, :].repeat(sims, 0), axis=1)
    out = pd.DataFrame({"player": field, "skill": mu, "rounds": [sk.get(p, (0, 0))[1] for p in field],
                        "win": (place == 1).mean(0), "top5": (place <= 5).mean(0), "top10": (place <= 10).mean(0),
                        "top20": (place <= 20).mean(0), "make_cut": made.mean(0)})
    return out.sort_values("win", ascending=False).reset_index(drop=True), (total, made)


def h2h(field, totals, pairs):
    """72-hole matchups: chance A beats B, the push chance, under books' cut rule."""
    total, made = totals
    ix = {p: i for i, p in enumerate(field)}
    rows = []
    for a, b in pairs:
        ta, tb = total[:, ix[a]], total[:, ix[b]]
        both_out = ~made[:, ix[a]] & ~made[:, ix[b]]
        a_win = (ta < tb) & ~both_out
        push = ((ta == tb) & ~both_out) | both_out  # both missing the cut: graded on 36 holes by most books; treated as a push here
        rows.append({"a": a, "b": b, "a_win": float(a_win.mean()), "push": float(push.mean())})
    return rows


def matchup_pairs(board, top=60):
    """Close matchups like the ones books post: each of the top players against the next two by skill."""
    t = board.sort_values("skill").head(top).player.tolist()
    return [(t[i], t[j]) for i in range(len(t)) for j in (i + 1, i + 2) if j < len(t)]


def backtest(rounds, events, start, sims=4000):
    """Walk forward event by event: skills from rounds before each event, simulate its real field, grade against the finish."""
    ev = events[(events.state == "post") & (pd.to_datetime(events.start, utc=True) >= pd.Timestamp(start, tz="UTC"))]
    rows, mrows = [], []
    for e in ev.itertuples():
        r = rounds[rounds.event_id.astype(str) == str(e.event_id)]
        if r.player.nunique() < 60 or r["round"].max() < 4:
            continue
        sk = skills(rounds, pd.Timestamp(e.start))
        field = sorted(r.player.unique())
        board, totals = simulate(field, sk, sims=sims, seed=int(str(e.event_id)[-6:]) if str(e.event_id)[-6:].isdigit() else 1)
        act = r.groupby("player").agg(strokes=("strokes", "sum"), n=("round", "nunique"))
        act["made"] = act.n >= 3
        fin = act[act.n == act.n.max()].strokes.rank(method="min")   # a mid-event withdrawal gets no place
        board["made"] = board.player.map(act.made).fillna(False)
        board["place"] = board.player.map(fin)
        board["event"], board["tour"], board["start"] = e.event, e.tour, e.start
        rows.append(board)
        for m in h2h(field, totals, matchup_pairs(board)):
            pa, pb = fin.get(m["a"]), fin.get(m["b"])
            # a withdrawal after the cut has no place and loses the matchup, like a missed cut
            ma = bool(act.made.get(m["a"], False)) and pa is not None
            mb = bool(act.made.get(m["b"], False)) and pb is not None
            if ma and mb:
                res = None if pa == pb else float(pa < pb)
            elif ma != mb:
                res = float(ma)
            else:
                res = None
            if res is not None and m["push"] < 0.5:
                p = m["a_win"] / (1 - m["push"])
                mrows.append({"event": e.event, "a": m["a"], "b": m["b"], "p_a": p, "a_won": res})
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(mrows)
