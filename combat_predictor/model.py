"""Winner: fighter Elo, one rating across weight classes, updated fight by fight in date order (so each logged chance is a true
pre-fight prediction). K is larger for a fighter's first few fights. The first-listed fighter (red corner: usually the favourite or
champion) gets a small learned edge.

Distance: a logistic model on the fight's weight class (women's and heavier classes differ a lot), five-round fights, both fighters'
own finish rates (shrunk toward their class's rate) and the Elo gap (mismatches end early). Refitted on all earlier fights.

Rounds: over L rounds = goes the distance, or is finished after L rounds; the finish time comes from the empirical spread of finish
times for that fight length. Winner and method are treated as independent ('A by decision' = A wins x goes the distance)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import ELO_K, ELO_K_NEW, ELO_START, FINISH_PRIOR, ROUND_SECONDS

PICK_MIN = 0.55


def elo_p(d):
    return 1 / (1 + 10 ** (-d / 400))


def prep(f):
    f = f.copy()
    f["date"] = pd.to_datetime(f.date, utc=True)
    f["winner"] = pd.to_numeric(f.winner, errors="coerce")
    f["rounds_sched"] = pd.to_numeric(f.rounds_sched, errors="coerce").fillna(3).clip(1, 5).astype(int)
    f["end_round"] = pd.to_numeric(f.end_round, errors="coerce")
    f["end_clock"] = pd.to_numeric(f.end_clock, errors="coerce")
    f["wc"] = f.weight_class.str.replace("Catchweight", "Catch Weight").fillna("")
    fin = f.status == "STATUS_FINAL"
    known = f.end_round.notna() & (f.end_clock.notna() | (f.end_round < f.rounds_sched))  # last round, no clock: unknown
    f["distance"] = np.where(fin & known,
                             ((f.end_round >= f.rounds_sched) & (f.end_clock >= ROUND_SECONDS - 1)).astype(float), np.nan)
    f["length"] = (f.end_round - 1) + f.end_clock / ROUND_SECONDS   # rounds fought
    return f


class State:
    """Ratings and finish records as of a moment, walked forward fight by fight."""

    def __init__(self, corner=20.0):  # red-corner edge in Elo points (back-test best of 0 / 20 / 40)
        self.r, self.n, self.fin, self.fights = {}, {}, {}, {}
        self.corner = corner

    def p1(self, a, b):
        return elo_p(self.r.get(a, ELO_START) - self.r.get(b, ELO_START) + self.corner)

    def features(self, a, b, wc, rounds_sched, class_rate):
        cr = class_rate.get(wc, 0.5)
        fa = (self.fin.get(a, 0) + FINISH_PRIOR * (1 - cr)) / (self.fights.get(a, 0) + FINISH_PRIOR)
        fb = (self.fin.get(b, 0) + FINISH_PRIOR * (1 - cr)) / (self.fights.get(b, 0) + FINISH_PRIOR)
        gap = abs(self.r.get(a, ELO_START) - self.r.get(b, ELO_START)) / 400
        lg = lambda x: np.log(np.clip(x, 0.02, 0.98) / (1 - np.clip(x, 0.02, 0.98)))  # noqa: E731
        return [lg(cr), lg(fa) + lg(fb), gap, float(rounds_sched == 5)]

    def update(self, row):
        a, b = row.f1, row.f2
        if row.winner in (1, 2):
            y = 1.0 if row.winner == 1 else 0.0
            e = self.p1(a, b)
            for p, s in ((a, 1), (b, -1)):
                k = ELO_K * (ELO_K_NEW if self.n.get(p, 0) < 3 else 1.0)
                self.r[p] = self.r.get(p, ELO_START) + s * k * (y - e)
                self.n[p] = self.n.get(p, 0) + 1
        if not np.isnan(row.distance):
            for p in (a, b):
                self.fights[p] = self.fights.get(p, 0) + 1
                self.fin[p] = self.fin.get(p, 0) + (1 - row.distance)


def finish_survival(f):
    """{rounds scheduled: function(L) -> share of finishes that came after L rounds}."""
    d = f[(f.distance == 0) & f.length.notna()]
    out = {}
    for rs in sorted({3, 5} | set(d.rounds_sched.dropna().astype(int))):
        own = d[d.rounds_sched == rs].length.values
        if len(own) <= 30:  # too few: finishes of fights scheduled at least this long that ended within rs rounds
            own = d[(d.rounds_sched >= rs) & (d.length <= rs)].length.values
        x = np.sort(own)
        out[rs] = (lambda L, x=x: float((x > L).mean()) if len(x) else 0.5)
    return out


def price(p1, p_dist, rounds_sched, surv):
    lines = [L for L in (1.5, 2.5, 3.5, 4.5) if L < max(rounds_sched, 3)]
    s = surv.get(rounds_sched) or surv.get(5 if rounds_sched >= 5 else 3) or (lambda L: 0.5)
    return {"p1": p1, "dist": p_dist,
            "over": {L: p_dist + (1 - p_dist) * s(L) for L in lines},
            "f1_dec": p1 * p_dist, "f1_finish": p1 * (1 - p_dist), "f2_dec": (1 - p1) * p_dist, "f2_finish": (1 - p1) * (1 - p_dist)}


def walk(f, backtest_from=None, refit_every=40):
    """Walk every fight in date order. Returns the final State, the fitted distance model and class rates, and (from
    backtest_from) the pre-fight prices of finished fights."""
    f = prep(f)
    f = f[f.status.isin(["STATUS_FINAL"])].sort_values(["date", "card_order"], ascending=[True, False])
    st = State()
    X, Y, rows = [], [], []
    clf, class_rate, surv = None, {}, {}
    cut = pd.Timestamp(backtest_from, tz="UTC") if backtest_from else None
    since = 0
    hist = []
    for r in f.itertuples(index=False):
        if since >= refit_every and len(Y) > 300:
            h = pd.DataFrame(hist)
            class_rate = h.groupby("wc").distance.mean().to_dict()
            clf = LogisticRegression(C=1.0).fit(np.array(X), np.array(Y))
            surv = finish_survival(h)
            since = 0
        feats = st.features(r.f1, r.f2, r.wc, r.rounds_sched, class_rate)
        if cut is not None and r.date >= cut and r.winner in (1, 2) and not np.isnan(r.distance) and clf is not None:
            p1 = st.p1(r.f1, r.f2)
            pdist = float(clf.predict_proba([feats])[0, 1])
            pr = price(p1, pdist, r.rounds_sched, surv)
            rows.append({"id": r.id, "date": r.date, "league": r.league, "wc": r.wc, "f1": r.f1, "f2": r.f2,
                         "rounds_sched": r.rounds_sched, "p1": p1, "p_dist": pdist, "y": int(r.winner == 1), "distance": r.distance,
                         "length": r.length, **{f"over_{L}": v for L, v in pr["over"].items()},
                         "n1": st.n.get(r.f1, 0), "n2": st.n.get(r.f2, 0)})
        if not np.isnan(r.distance):
            X.append(feats)
            Y.append(int(r.distance))
            hist.append({"wc": r.wc, "distance": r.distance, "length": r.length, "rounds_sched": r.rounds_sched})
        st.update(r)
        since += 1
    h = pd.DataFrame(hist)
    class_rate = h.groupby("wc").distance.mean().to_dict() if len(h) else {}
    clf = LogisticRegression(C=1.0).fit(np.array(X), np.array(Y)) if len(Y) > 300 else None
    return st, clf, class_rate, finish_survival(h) if len(h) else {}, pd.DataFrame(rows)
