"""Runs model. Every team gets an attack and a run-prevention strength, plus one home edge per league, fitted by weighted Poisson
regression on that league's results (recent games count more; winter leagues forget fastest). The starting pitcher then scales the
opponent's expected runs: his runs allowed per inning against his own team's starters' average, shrunk toward that average by
SP_PRIOR_IP innings, applied to the SP_SHARE of the game a starter covers.

Runs are more spread out than a Poisson count, so each side's runs follow a negative binomial with a dispersion fitted per league.
A regulation tie goes to extra innings: the stronger side is a little more likely to win it, nearly always by one run: the loser adds 0-2
runs and the winner one more, so the total rises by 1, 3 or 5. From the joint score grid come the moneyline, run line, total and team-total chances."""
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.linear_model import PoissonRegressor

from config import HALF_LIFE_DAYS, LEAGUES, RIDGE, SHRINK, SP_PRIOR_IP, SP_SHARE

MAX_RUNS = 30
PICK_MIN, PICK_MAX = 0.55, 0.80
EXTRA = {0: 0.65, 1: 0.27, 2: 0.08}  # extra innings: runs the loser adds (the winner adds one more)
RL = 1.5


def finished(g):
    d = g[(g.state == "Final") & g.hs.notna() & g.as_.notna()].copy()
    d["hs"], d["as_"] = d.hs.astype(int), d.as_.astype(int)
    d["date"] = pd.to_datetime(d.date, utc=True)
    return d


def lg_name(league):
    return LEAGUES.get(int(league), str(league))


def fit(results, league, asof):
    """A function (home, away) -> (expected home runs, expected away runs) and the league's mean runs and dispersion, from this
    league's results before `asof`. None when there are too few games."""
    name = lg_name(league)
    d = results[(results.league.astype(int).map(lg_name) == name) & (results.date < asof)]
    d = d[d.date > asof - pd.Timedelta(days=400)]
    if len(d) < 60:
        return None
    hl = HALF_LIFE_DAYS.get(name, HALF_LIFE_DAYS["default"])
    shrink = SHRINK.get(name, SHRINK["default"])
    teams = sorted(set(d.home) | set(d.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    wt = 0.5 ** ((asof - d.date).dt.days.values / hl)
    X = np.zeros((2 * len(d), 2 * n + 1))
    y = np.zeros(2 * len(d))
    w = np.repeat(wt, 2)
    for k, r in enumerate(d.itertuples()):
        X[2 * k, ix[r.home]], X[2 * k, n + ix[r.away]], X[2 * k, 2 * n] = 1, 1, 1
        X[2 * k + 1, ix[r.away]], X[2 * k + 1, n + ix[r.home]] = 1, 1
        y[2 * k], y[2 * k + 1] = r.hs, r.as_
    pr = PoissonRegressor(alpha=RIDGE, max_iter=3000).fit(X, y, sample_weight=w)
    mean_h, mean_a = np.average(d.hs, weights=wt), np.average(d.as_, weights=wt)
    # dispersion: var = mu + mu^2 / r, from the model's residuals
    mu = pr.predict(X)
    excess = np.average((y - mu) ** 2 - mu, weights=w)
    r_disp = float(np.clip(np.average(mu ** 2, weights=w) / max(excess, 1e-6), 2.0, 60.0))

    def lam(home, away):
        out = []
        for att, de, h, mean in ((home, away, 1, mean_h), (away, home, 0, mean_a)):
            v = np.zeros(2 * n + 1)
            if att in ix:
                v[ix[att]] = 1
            if de in ix:
                v[n + ix[de]] = 1
            v[2 * n] = h
            raw = float(pr.predict(v[None])[0])
            out.append(raw ** (1 - shrink) * mean ** shrink)
        return tuple(out)
    return {"lam": lam, "r": r_disp, "mean": (mean_h + mean_a) / 2, "teams": set(teams)}


def starters(results, asof):
    """{pitcher id: (runs, innings)} and {team: (runs, innings)} for starters, from games before `asof` (last 400 days)."""
    d = results[(results.date < asof) & (results.date > asof - pd.Timedelta(days=400))]
    rows = []
    for side in ("home", "away"):
        x = d[[f"{side}_sp_id", f"{side}_sp_r", f"{side}_sp_ip", side]].dropna()
        x.columns = ["pid", "r", "ip", "team"]
        rows.append(x)
    s = pd.concat(rows)
    if not len(s):
        return {}, {}
    s["pid"] = s.pid.astype(float).astype(int)
    per = s.groupby("pid")[["r", "ip"]].sum()
    team = s.groupby("team")[["r", "ip"]].sum()
    return {k: (v.r, v.ip) for k, v in per.iterrows()}, {k: (v.r, v.ip) for k, v in team.iterrows()}


def sp_factor(pid, team, sp, team_sp):
    """How many of his team's usual starter runs this starter allows (1 = his team's average starter)."""
    tr, ti = team_sp.get(team, (0.0, 0.0))
    if ti < 20 or pid is None or (isinstance(pid, float) and np.isnan(pid)):
        return 1.0
    base = tr / ti
    r, i = sp.get(int(pid), (0.0, 0.0))
    rate = (r + base * SP_PRIOR_IP) / (i + SP_PRIOR_IP)
    f = rate / base if base > 0 else 1.0
    return float(np.clip((1 - SP_SHARE) + SP_SHARE * f, 0.75, 1.3))


def grid(lh, la, r):
    """Joint chance of every final score, with extra innings resolved."""
    k = np.arange(MAX_RUNS + 1)
    ph = nbinom.pmf(k, r, r / (r + lh))
    pa = nbinom.pmf(k, r, r / (r + la))
    g = np.outer(ph, pa)
    tie = np.diag(g).copy()
    np.fill_diagonal(g, 0.0)
    p_home_xtra = 0.5 + 0.5 * (lh - la) / (lh + la)
    for s, pt in enumerate(tie):  # noqa: B007
        if pt == 0:
            continue
        for lose_extra, w in EXTRA.items():
            for home_wins, pw in ((True, p_home_xtra), (False, 1 - p_home_xtra)):
                hh = s + lose_extra + (1 if home_wins else 0)
                aa = s + lose_extra + (0 if home_wins else 1)
                if hh <= MAX_RUNS and aa <= MAX_RUNS:
                    g[hh, aa] += pt * w * pw
    return g / g.sum()


def markets(g):
    n = g.shape[0]
    hh, aa = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    tot, marg = hh + aa, hh - aa

    def p(mask):
        return float(g[mask].sum())
    out = {"home_win": p(marg > 0), "home_-1.5": p(marg >= 2), "away_-1.5": p(marg <= -2), "exp_total": float((g * tot).sum()),
           "exp_home": float((g * hh).sum()), "exp_away": float((g * aa).sum())}
    out["total_over"] = {L: p(tot > L) for L in np.arange(4.5, 20.0, 1.0)}
    out["home_over"] = {L: p(hh > L) for L in np.arange(0.5, 10.0, 1.0)}
    out["away_over"] = {L: p(aa > L) for L in np.arange(0.5, 10.0, 1.0)}
    return out


def fair_line(over):
    return float(min(over, key=lambda L: abs(over[L] - 0.5)))


def picks(mk, home, away):
    hw = mk["home_win"]
    fav, dog = (home, away) if hw >= 0.5 else (away, home)
    p_fav = max(hw, 1 - hw)
    fav_rl = mk["home_-1.5"] if fav == home else mk["away_-1.5"]
    rl = (fav, -RL, fav_rl) if fav_rl >= 0.5 else (dog, RL, 1 - fav_rl)

    def best(c):
        ok = [x for x in c if PICK_MIN <= x[2] <= PICK_MAX]
        return min(ok, key=lambda x: abs(x[2] - 0.62)) if ok else max(c, key=lambda x: x[2])
    total = best([("Over", L, v) for L, v in mk["total_over"].items()] + [("Under", L, 1 - v) for L, v in mk["total_over"].items()])
    tt = best([(f"{home} Over", L, v) for L, v in mk["home_over"].items()] + [(f"{home} Under", L, 1 - v) for L, v in mk["home_over"].items()] +
              [(f"{away} Over", L, v) for L, v in mk["away_over"].items()] + [(f"{away} Under", L, 1 - v) for L, v in mk["away_over"].items()])
    return {"ml": (fav, p_fav), "rl": rl, "total": total, "tt": tt, "fair_total": fair_line(mk["total_over"]),
            "fair_home_tt": fair_line(mk["home_over"]), "fair_away_tt": fair_line(mk["away_over"])}


def grade(pk, home, away, hs, as_):
    fav, _ = pk["ml"]
    out = {"ml_hit": int((hs > as_) == (fav == home))}
    pl, line, _ = pk["rl"]
    m = hs - as_ if pl == home else as_ - hs
    out["rl_hit"] = int(m + line > 0)
    side, line, _ = pk["total"]
    out["total_hit"] = int((hs + as_ > line) == (side == "Over"))
    side, line, _ = pk["tt"]
    team_runs = hs if side.rsplit(" ", 1)[0] == home else as_
    out["tt_hit"] = int((team_runs > line) == side.endswith("Over"))
    return out


def predict_games(games, results, asof):
    """Price every game in `games` with models fitted on `results` before `asof` (one fit per league, for this `asof` only)."""
    fits = {}
    sp, team_sp = starters(results, asof)
    out = []
    for r in games.itertuples():
        key = lg_name(r.league)
        if key not in fits:
            fits[key] = fit(results, r.league, asof)
        f = fits[key]
        if f is None:
            continue
        lh, la = f["lam"](r.home, r.away)
        fh = sp_factor(r.away_sp_id, r.away, sp, team_sp)   # the away starter limits the home side's runs
        fa = sp_factor(r.home_sp_id, r.home, sp, team_sp)
        lh, la = lh * fh, la * fa
        mk = markets(grid(lh, la, f["r"]))
        pk = picks(mk, r.home, r.away)
        out.append({"id": r.id, "league": key, "date": r.date, "home": r.home, "away": r.away, "lam_home": lh, "lam_away": la,
                    "home_sp": r.home_sp, "away_sp": r.away_sp, "sp_adj_home": fh, "sp_adj_away": fa,
                    "new_team": r.home not in f["teams"] or r.away not in f["teams"], **mk, "picks": pk})
    return out


def backtest(g, start, step_days=7):
    """Walk forward a week at a time: refit on everything before the week, price the week's games with the starters who actually
    started (in MLB they are announced the day before)."""
    res = finished(g)
    res = res[res.game_type.astype(str) != "S"]
    rows = []
    t = pd.Timestamp(start, tz="UTC")
    end = res.date.max() if len(res) else t
    while t <= end:
        wk = res[(res.date >= t) & (res.date < t + pd.Timedelta(days=step_days))]
        if len(wk):
            for x in predict_games(wk, res, t):
                gm = wk[wk.id == x["id"]].iloc[0]
                pk = x["picks"]
                row = {k: x[k] for k in ("id", "league", "date", "home", "away", "lam_home", "lam_away", "home_win", "exp_total",
                                         "sp_adj_home", "sp_adj_away")}
                row.update(hs=gm.hs, as_=gm.as_, ml_p=pk["ml"][1], rl_p=pk["rl"][2], total_p=pk["total"][2], tt_p=pk["tt"][2],
                           fair_total=pk["fair_total"], **grade(pk, x["home"], x["away"], gm.hs, gm.as_))
                rows.append(row)
        t += pd.Timedelta(days=step_days)
    return pd.DataFrame(rows)
