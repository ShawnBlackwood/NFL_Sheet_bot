"""Two layers.

1. Surface Elo (match winner). Every player has an overall rating and one per surface (hard, clay, grass); a match's chance blends the
   two. K shrinks as a player plays more (FiveThirtyEight's tennis Elo), so newcomers move fast and veterans slowly. Walkovers and
   retirements are skipped. Ratings are updated match by match in date order, so the chance logged before each match is a true
   out-of-sample prediction (that is the walk-forward backtest).

2. Serve model (sets and games). Each player's chance of winning a point on serve is the tour/surface average plus or minus a gap,
   chosen so the point-by-point model's match chance equals the Elo chance. From those two serve chances an exact game -> set ->
   match calculation gives every set score and every games total, and from those the set spread, total games and game spread chances.
   A learned 'totals tilt' slides the games-total curve: a tour-wide part (the serve model runs about a game long) plus each
   player's own part (whether their matches run long or short against the model, shrunk toward zero: big servers play more
   tiebreaks and more games)."""
from functools import lru_cache
import math

import numpy as np
import pandas as pd

from config import ELO_START, SERVE_BASE, SURFACE_WEIGHT

PICK_MIN, PICK_MAX = 0.55, 0.80
TILT_PRIOR = 12          # matches of evidence before a player's totals tilt counts half
TILT_DECAY = 0.08        # each match moves the tilt this much of the way to the latest residual
SAMPLES_FULL = 25        # matches before a player's Elo chance is trusted fully (fewer: pulled toward 50%)


# ---------- Elo ----------

def k_factor(n):
    return 250.0 / (n + 5) ** 0.4


def elo_p(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


class Ratings:
    def __init__(self):
        self.r, self.rs, self.n, self.ns = {}, {}, {}, {}
        self.tilt, self.tn = {}, {}
        self.last = {}
        self.bias = {3: 0.0, 5: 0.0}   # tour-wide: how far totals run over (+) or under (-) the serve model, by match length

    def chance(self, a, b, surf):
        ra, rb = self.r.get(a, ELO_START), self.r.get(b, ELO_START)
        sa, sb = self.rs.get((a, surf), ra), self.rs.get((b, surf), rb)
        diff = (1 - SURFACE_WEIGHT) * (ra - rb) + SURFACE_WEIGHT * (sa - sb)
        p = elo_p(diff)
        trust = min(1.0, min(self.n.get(a, 0), self.n.get(b, 0)) / SAMPLES_FULL) ** 0.5
        return 0.5 + (p - 0.5) * (0.6 + 0.4 * trust)

    def totals_tilt(self, a, b, best_of=3):
        out = self.bias.get(best_of, 0.0)
        for p in (a, b):
            n = self.tn.get(p, 0)
            out += self.tilt.get(p, 0.0) * n / (n + TILT_PRIOR)
        return out

    def update(self, a, b, surf, a_won, date):
        ra, rb = self.r.get(a, ELO_START), self.r.get(b, ELO_START)
        sa, sb = self.rs.get((a, surf), ra), self.rs.get((b, surf), rb)
        y = 1.0 if a_won else 0.0
        e = elo_p(ra - rb)
        es = elo_p(sa - sb)
        na, nb = self.n.get(a, 0), self.n.get(b, 0)
        nsa, nsb = self.ns.get((a, surf), 0), self.ns.get((b, surf), 0)
        self.r[a], self.r[b] = ra + k_factor(na) * (y - e), rb - k_factor(nb) * (y - e)
        self.rs[(a, surf)], self.rs[(b, surf)] = sa + k_factor(nsa) * (y - es), sb - k_factor(nsb) * (y - es)
        self.n[a], self.n[b] = na + 1, nb + 1
        self.ns[(a, surf)], self.ns[(b, surf)] = nsa + 1, nsb + 1
        self.last[a] = self.last[b] = date

    def update_tilt(self, a, b, resid, best_of=3):
        """resid: actual total games minus the un-tilted serve model's expected total."""
        self.bias[best_of] = 0.98 * self.bias.get(best_of, 0.0) + 0.02 * resid
        resid -= self.bias[best_of]
        for p in (a, b):
            self.tilt[p] = (1 - TILT_DECAY) * self.tilt.get(p, 0.0) + TILT_DECAY * resid / 2
            self.tn[p] = self.tn.get(p, 0) + 1


# ---------- serve model ----------

def hold(p):
    """Chance the server holds, given the chance p of winning each point on serve."""
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * p ** 3 * q ** 3 * p * p / (1 - 2 * p * q)


@lru_cache(maxsize=None)
def tiebreak(a, b):
    """Chance player A wins a 7-point tiebreak when A serves its first point; a, b = each player's point-on-serve chance."""
    # serving order in a tiebreak: A, B, B, A, A, B, B, ...  point k (0-based) served by A if ((k + 1) // 2) % 2 == 0
    dp = {(0, 0): 1.0}
    win = 0.0
    for _ in range(12):
        nxt = {}
        for (i, j), pr in dp.items():
            k = i + j
            pa = a if ((k + 1) // 2) % 2 == 0 else 1 - b
            for (ni, nj), w in (((i + 1, j), pa), ((i, j + 1), 1 - pa)):
                if ni == 7:
                    win += pr * w
                elif nj == 7:
                    pass
                else:
                    nxt[(ni, nj)] = nxt.get((ni, nj), 0) + pr * w
        dp = nxt
    six = dp.get((6, 6), 0.0)
    # from 6-6 on: points come in pairs (A serves one, B the other) until someone wins both of a pair
    both = a * (1 - b)
    lose_both = (1 - a) * b
    deuce = both / (both + lose_both) if both + lose_both > 0 else 0.5
    return win + six * deuce


@lru_cache(maxsize=None)
def set_dist(a, b):
    """Final set scores {(games A, games B): chance} with A serving first. Tiebreak at 6-6 (counted as 7-6)."""
    ha, hb = hold(a), hold(b)
    tb = tiebreak(a, b)
    dp = {(0, 0): 1.0}
    out = {}
    for _ in range(12):
        nxt = {}
        for (i, j), pr in dp.items():
            srv_a = (i + j) % 2 == 0
            pw = ha if srv_a else 1 - hb
            for (ni, nj), w in (((i + 1, j), pw), ((i, j + 1), 1 - pw)):
                if (ni >= 6 and ni - nj >= 2) or (nj >= 6 and nj - ni >= 2) or ni == 7 or nj == 7:
                    out[(ni, nj)] = out.get((ni, nj), 0) + pr * w
                else:
                    nxt[(ni, nj)] = nxt.get((ni, nj), 0) + pr * w
        dp = nxt
    six = dp.get((6, 6), 0.0)
    out[(7, 6)] = out.get((7, 6), 0) + six * tb
    out[(6, 7)] = out.get((6, 7), 0) + six * (1 - tb)
    return out


@lru_cache(maxsize=None)
def match_dist(a, b, best_of):
    """{(sets A, sets B, games A, games B): chance}, averaged over who serves first."""
    need = best_of // 2 + 1
    final = {}
    for first_a, w0 in ((True, 0.5), (False, 0.5)):
        dp = {(0, 0, 0, 0, first_a): w0}
        while dp:
            nxt = {}
            for (s1, s2, g1, g2, fa), pr in dp.items():
                sd = set_dist(a, b) if fa else {(y, x): v for (x, y), v in set_dist(b, a).items()}
                for (x, y), v in sd.items():
                    n1, n2 = s1 + (x > y), s2 + (y > x)
                    nfa = fa if (x + y) % 2 == 0 else not fa
                    key = (n1, n2, g1 + x, g2 + y)
                    if n1 == need or n2 == need:
                        final[key] = final.get(key, 0) + pr * v
                    else:
                        k2 = key + (nfa,)
                        nxt[k2] = nxt.get(k2, 0) + pr * v
            dp = nxt
    return final


def _r(x, step):
    return round(round(x / step) * step, 4)


def win_chance(a, b, best_of):
    return sum(v for (s1, s2, _, _), v in match_dist(a, b, best_of).items() if s1 > s2)


def serve_pair(p_match, base, best_of):
    """Serve chances (a, b) around `base` whose match chance (best of `best_of`) is p_match. Grid-rounded so results cache."""
    lo, hi = -0.2, 0.2
    for _ in range(16):
        mid = (lo + hi) / 2
        a, b = _r(base + mid, 0.0025), _r(base - mid, 0.0025)
        if win_chance(a, b, best_of) < p_match:
            lo = mid
        else:
            hi = mid
    mid = (lo + hi) / 2
    return _r(base + mid, 0.0025), _r(base - mid, 0.0025)


def bo5_from_bo3(p3):
    """Elo is fitted on mostly best-of-3 results; a best-of-5 match stretches the same per-set edge."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        s = (lo + hi) / 2
        if s * s * (3 - 2 * s) < p3:
            lo = s
        else:
            hi = s
    s = (lo + hi) / 2
    return s ** 3 * (1 + 3 * (1 - s) + 6 * (1 - s) ** 2)


def markets(p3, tour, surf, best_of, tilt=0.0):
    """Everything the bot prices for one match, player 1's view. p3: Elo chance (best-of-3 scale). tilt: extra expected games."""
    p = bo5_from_bo3(p3) if best_of == 5 else p3
    base = SERVE_BASE.get((tour, surf), SERVE_BASE[(tour, "Hard")])
    a, b = serve_pair(p, base, best_of)
    d = match_dist(a, b, best_of)
    tot, marg, sets = {}, {}, {}
    for (s1, s2, g1, g2), v in d.items():
        tot[g1 + g2 + tilt] = tot.get(g1 + g2 + tilt, 0) + v  # the learned tilt slides the whole games-total curve
        marg[g1 - g2] = marg.get(g1 - g2, 0) + v
        sets[(s1, s2)] = sets.get((s1, s2), 0) + v
    raw = sum((g1 + g2) * v for (_, _, g1, g2), v in d.items())
    return {"p": p, "serve1": a, "serve2": b, "total": tot, "margin": marg, "sets": sets, "raw_total": raw}


def mean_total(d):
    return sum((g1 + g2) * v for (_, _, g1, g2), v in d.items())


def p_over(tot, line):
    return sum(v for t, v in tot.items() if t > line)


def p_cover(marg, line):
    """Chance player 1 covers `line` games (line -3.5 means wins by 4+ games; +3.5 means loses by 3 or fewer, or wins)."""
    return sum(v for m, v in marg.items() if m + line > 0)


def fair_line(dist, cover):
    """The .5 line nearest a 50/50 split."""
    lines = np.arange(-30.5, 70.5, 1.0)
    return float(min(lines, key=lambda L: abs(cover(dist, L) - 0.5)))


def picks(mk, p1, p2, best_of):
    """The bot's picks: winner, set spread, games total, game spread. Line picks are the most likely side whose chance is
    between PICK_MIN and PICK_MAX (sure things pay too little)."""
    fav, dog, pf = (p1, p2, mk["p"]) if mk["p"] >= 0.5 else (p2, p1, 1 - mk["p"])
    sign = 1 if fav == p1 else -1
    need = best_of // 2 + 1
    # set spread -1.5: favourite wins without dropping more than (need - 2) sets
    fav_sets = sum(v for (s1, s2), v in mk["sets"].items() if (s1 - s2) * sign >= 2)
    set_pick = (fav, -1.5, fav_sets) if fav_sets >= 0.5 else (dog, 1.5, 1 - fav_sets)
    totals = list(np.arange(17.5, 30.0, 1.0)) if best_of == 3 else list(np.arange(31.5, 46.0, 1.0))
    cands = [("Over", L, p_over(mk["total"], L)) for L in totals] + [("Under", L, 1 - p_over(mk["total"], L)) for L in totals]
    marg = mk["margin"] if sign == 1 else {-m: v for m, v in mk["margin"].items()}
    gs = [(fav, -L, p_cover(marg, -L)) for L in np.arange(1.5, 9.0, 1.0)] + \
         [(dog, L, 1 - p_cover(marg, -L)) for L in np.arange(1.5, 9.0, 1.0)]

    def best(c):
        ok = [x for x in c if PICK_MIN <= x[2] <= PICK_MAX]
        # among the in-range options, the one nearest the middle of the band: a real line, not a near-lock
        return min(ok, key=lambda x: abs(x[2] - 0.65)) if ok else max(c, key=lambda x: x[2])
    return {"winner": (fav, pf), "sets": set_pick, "total": best(cands), "games": best(gs),
            "fair_total": fair_line(mk["total"], p_over), "fair_spread": fair_line(marg, p_cover), "fav": fav,
            "exp_total": sum(t * v for t, v in mk["total"].items())}


# ---------- history ----------

def best_of(row):
    return 5 if (row.tour == "ATP" and str(row.major) == "True" and not str(row["round"]).startswith("Qualifying")
                 and str(row.tournament) != "Olympics") else 3


def finished(m):
    d = m[m.status.isin(["STATUS_FINAL"]) & m.winner.astype(str).isin(["1", "2", "1.0", "2.0"])].copy()
    d["winner"] = d.winner.astype(float).astype(int)
    return d


def run_history(m, surface_of, backtest_from=None, games_sample_days=120):
    """Walk through every finished match in date order. Returns the ratings after the last match and, for matches on or after
    backtest_from, the chances the bot would have given before each match (with games markets for the last games_sample_days)."""
    R = Ratings()
    d = finished(m).sort_values("date")
    rows = []
    cut = pd.Timestamp(backtest_from, tz="UTC") if backtest_from else None
    games_cut = pd.to_datetime(d.date, utc=True).max() - pd.Timedelta(days=games_sample_days) if len(d) else None
    for r in d.itertuples(index=False):
        rr = pd.Series(r._asdict())
        surf = surface_of(r.tournament)
        p3 = R.chance(r.p1, r.p2, surf)
        when = pd.to_datetime(r.date, utc=True)
        bo = best_of(rr)
        tilt = R.totals_tilt(r.p1, r.p2, bo)
        need_games = games_cut is not None and when >= games_cut
        mk = markets(p3, r.tour, surf, bo, tilt)  # every match: its expected total feeds the players' totals tilt
        exp_total = sum(t * v for t, v in mk["total"].items())
        if cut is not None and when >= cut:
            row = {"id": r.id, "date": r.date, "tour": r.tour, "surface": surf, "best_of": bo, "p1": r.p1, "p2": r.p2,
                   "p1_win": mk["p"], "y": int(r.winner == 1), "g1": r.g1, "g2": r.g2, "s1": r.s1, "s2": r.s2,
                   "exp_total": exp_total}
            if need_games:
                pk = picks(mk, r.p1, r.p2, bo)
                row.update(grade_row(pk, r.p1, r.p2, r.winner, r.g1, r.g2, r.s1, r.s2))
            rows.append(row)
        R.update(r.p1, r.p2, surf, r.winner == 1, r.date)
        R.update_tilt(r.p1, r.p2, (r.g1 + r.g2) - mk["raw_total"], bo)
    return R, pd.DataFrame(rows)


def grade_row(pk, p1, p2, winner, g1, g2, s1, s2):
    """Pick chances and hits for one finished match."""
    def margin_for(player, gx, gy):
        return gx - gy if player == p1 else gy - gx
    fav, pf = pk["winner"]
    out = {"winner_pick": fav, "winner_p": pf, "winner_hit": int((winner == 1) == (fav == p1))}
    pl, line, pr = pk["sets"]
    out.update(sets_pick=f"{pl} {line:+.1f} sets", sets_p=pr, sets_hit=int(margin_for(pl, s1, s2) + line > 0))
    side, line, pr = pk["total"]
    t = g1 + g2
    out.update(total_pick=f"{side} {line:.1f} games", total_p=pr, total_hit=int((t > line) == (side == "Over")))
    pl, line, pr = pk["games"]
    out.update(games_pick=f"{pl} {line:+.1f} games", games_p=pr, games_hit=int(margin_for(pl, g1, g2) + line > 0))
    return out
