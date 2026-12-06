"""Daily lineup: every game on one day's slate, graded against its posted line, with the picks worth playing and the locks.

    python tools/lineup/build.py [--date YYYY-MM-DD] [--out lineup.html] [--json lineup.json]

Sources, per sport:
  Men's and women's college hoops  the CBB bot's latest projections (cbb-model-memory pred_log), blended with ESPN's BPI and the line
  NHL                              the NHL bot's expected goals (nhl-model-memory game_log)
  Soccer                           the soccer bot's expected goals (soccer-model-memory pred_log); leagues it does not cover get a
                                   goals model fit here from a year of ESPN results; priced against Polymarket's lines
  NBA, NFL, college football       ESPN's BPI / FPI matchup predictor
  Player props                     NBA and NHL bots' prop logs; NFL props the NFL bot priced on Polymarket (nfl-model-memory market_bets)
The model's chance on each side is compared with what the line needs to break even (52.4% at -110, or the market's own price).

Calls
  My pick  the model clears the break-even by a real margin (and, for college spreads, the bot and BPI agree on the side)
  Lean     a smaller edge
  Pass     no edge
  Risk pick  a pick the model gives under 60%: worth it on price, but it loses often
  Alternatives  under each pick, the same bet at Polymarket's other lines: the safer and the riskier (bigger payout) versions,
           each marked Viable (the model is at least as sure as the price; a long shot under 35%), Not viable, or Can't add (99%+)
  Lock     shown beside any call: the model and the market both rate it very likely and the model still likes the price, or for a
           college spread, the bot and BPI both clear the line by a wide margin
Anchor (shown beside any game): the surest Polymarket leg on it, priced 90-99% (Polymarket won't add a 99%+ market to a slip),
           with the model at least as sure as the market.
The memory branches must be fetched first (git fetch origin cbb-model-memory nhl-model-memory soccer-model-memory nba-model-memory nfl-model-memory)."""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import re
import subprocess
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm, poisson

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.market import blend, fair_price  # noqa: E402

CT = ZoneInfo("America/Chicago")
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
GAMMA = "https://gamma-api.polymarket.com"
HERE = Path(__file__).parent
BE = 110 / 210  # break-even at -110
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0"

US = {"NBA": "basketball/nba", "NHL": "hockey/nhl", "NCAAM": "basketball/mens-college-basketball",
      "NCAAW": "basketball/womens-college-basketball", "CFB": "football/college-football", "NFL": "football/nfl"}
SOCCER = {"eng.1": ("England", "premier-league"), "esp.1": ("Spain", "la-liga"), "ger.1": ("Germany", "bundesliga"),
          "ita.1": ("Italy", "sea"), "fra.1": ("France", "ligue-1"), "por.1": ("Portugal", "primeira-liga"),
          "ned.1": ("Netherlands", "ere"), "eng.2": ("England Ch.", "efl-championship"), "mex.1": ("Mexico", "mex"),
          "usa.1": ("MLS", "mls"), "tur.1": ("Turkey", "tur"), "ksa.1": ("Saudi Arabia", "saudi-professional-league"),
          "jpn.1": ("Japan", None), "uefa.champions": ("Champions League", "ucl"), "uefa.europa": ("Europa League", "uel")}
LABEL = {"NBA": "NBA", "NHL": "NHL", "NCAAM": "Men's college hoops", "NCAAW": "Women's college hoops", "CFB": "College football",
         "NFL": "NFL", "SOC": "Soccer"}
US_TAG = {"NBA": "nba", "NHL": "nhl", "NCAAM": "ncaa-basketball", "NCAAW": "cwbb", "CFB": "cfb", "NFL": "nfl"}
ANCHOR = (0.90, 0.99)  # anchors are priced 90-99%: Polymarket won't add a 99%+ market to a slip
SD = {"NBA": 12.5, "CFB": 14.5, "NFL": 13.5, "NCAAM": 11.0, "NCAAW": 11.5}


def get(url, **params):
    for _ in range(3):
        try:
            r = S.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            pass
    return {}


def memory(branch, path):
    try:
        raw = subprocess.run(["git", "show", f"origin/{branch}:{path}"], capture_output=True, check=True).stdout
        return pd.read_csv(io.BytesIO(gzip.decompress(raw)), low_memory=False)
    except Exception as e:
        print(f"memory {branch}:{path} unavailable ({e.__class__.__name__}); that sport falls back to ESPN")
        return pd.DataFrame()


def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s)


STOP = {"fc", "cf", "sc", "ac", "afc", "al", "club", "saudi", "de", "united", "city", "the", "sk", "cd", "rcd", "ud", "1909", "07",
        "calcio", "deportivo", "as", "cs", "vs", "fk", "if", "bk", "and"}


# Extra words Polymarket uses for a team that ESPN's name doesn't give (keys are norm_txt'd ESPN names or parts of them).
# Alias words are kept even when short ("az"). Never add one that another team in the same league could also match.
ALIASES = {
    "koln": {"cologne"},
    "az alkmaar": {"az"},
    "internazionale": {"inter"},
    "paris saint germain": {"psg"},
    "wolverhampton wanderers": {"wolves"},
    "tottenham hotspur": {"spurs"},
    "borussia monchengladbach": {"gladbach"},
    "atletico madrid": {"atleti"},
    "bayern munchen": {"munich", "bayern"},
}


def tokens(name):
    n = " ".join(norm_txt(name).split())
    extra = set().union(*(v for k, v in ALIASES.items() if re.search(rf"\b{k}\b", n)))
    return {t for t in n.split() if t not in STOP and len(t) > 2} | extra


def mentions(text, team):
    tk = tokens(team)
    words = set(norm_txt(text).split())
    return bool(tk & words) or any(t in norm_txt(text) for t in tk if len(t) >= 5)


def side_of(text, home, away, both=False):
    """Which team a market line names: "home", "away" or None. Words both names share (Feyenoord Rotterdam and Sparta
    Rotterdam, two Uniteds) do not count; with nothing left to tell them apart, the line is skipped rather than guessed.
    both=True: does the text name each team by a word of its own?"""
    th, ta = tokens(home), tokens(away)
    th, ta = th - ta, ta - th
    if not th or not ta:  # e.g. Manchester United and Manchester City: the usually ignored words are what tell them apart
        full = lambda n: {x for x in norm_txt(n).split() if len(x) > 2 and x not in ("the", "and", "vs")}
        th, ta = full(home) - full(away), full(away) - full(home)
    w, t = set(norm_txt(text).split()), norm_txt(text)
    hit = lambda tk: len(tk & w) + sum(1 for x in tk - w if len(x) >= 5 and x in t)
    h, a = hit(th), hit(ta)
    if both:
        return h > 0 and a > 0
    return "home" if h > a else "away" if a > h else None


# ---------------------------------------------------------------- slate

def slate(day):
    ymd = day.strftime("%Y%m%d")
    jobs = [(k, p, "&groups=50" if k in ("NCAAM", "NCAAW") else ("&groups=80" if k == "CFB" else "")) for k, p in US.items()]
    jobs += [("SOC:" + lg, "soccer/" + lg, "") for lg in SOCCER]

    def board(j):
        k, p, ex = j
        return k, p, get(f"{ESPN}/{p}/scoreboard?dates={ymd}&limit=400{ex}").get("events", [])

    evs = []
    with cf.ThreadPoolExecutor(16) as ex:
        for k, p, es in ex.map(board, jobs):
            evs += [(k, p, e) for e in es]

    def summ(a):
        k, p, e = a
        return k, e, get(f"{ESPN}/{p}/summary", event=e["id"]) if not k.startswith("SOC") else {}

    rows = []
    with cf.ThreadPoolExecutor(24) as ex:
        for k, e, s in ex.map(summ, evs):
            c = e["competitions"][0]
            t = {x["homeAway"]: x for x in c["competitors"]}
            if e["status"]["type"]["state"] != "pre":
                continue
            o = (c.get("odds") or [{}])[0] or {}
            pc = (s.get("pickcenter") or [{}]) or [{}]
            pc = pc[0] if pc else {}
            pr = s.get("predictor") or {}
            ph = (pr.get("homeTeam") or {}).get("gameProjection")
            rk = lambda x: (x.get("curatedRank") or {}).get("current")
            rows.append(dict(sport=k, id=str(e["id"]), date=pd.Timestamp(e["date"]), home=t["home"]["team"]["displayName"],
                             away=t["away"]["team"]["displayName"], hab=t["home"]["team"].get("abbreviation", ""),
                             aab=t["away"]["team"].get("abbreviation", ""), hrank=rk(t["home"]), arank=rk(t["away"]),
                             details=o.get("details") or pc.get("details"), ou=o.get("overUnder") or pc.get("overUnder"),
                             hml=(o.get("homeTeamOdds") or {}).get("moneyLine"), aml=(o.get("awayTeamOdds") or {}).get("moneyLine"),
                             p_espn=float(ph) / 100 if ph not in (None, "") else np.nan))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["ct"] = d.date.dt.tz_convert(CT)
    d = d[d.ct.dt.date == day].drop_duplicates("id")
    return d.sort_values("date").reset_index(drop=True)


def line_home(r):
    if not isinstance(r.details, str) or " " not in r.details:
        return None
    ab, v = r.details.rsplit(" ", 1)
    try:
        v = float(v)
    except ValueError:
        return None
    if ab == r.hab:
        return v
    if ab == r.aab:
        return -v
    return None


def imp(ml):
    ml = float(ml)
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def american(p):
    return f"{-round(100 * p / (1 - p)):+d}" if p >= .5 else f"+{round(100 * (1 - p) / p)}"


# ---------------------------------------------------------------- per-sport grading
# every function returns a list of candidate sides: (pick text, model chance, break-even, extra) and the model line

def basketball_cbb(r, log):
    league = "cbb" if r.sport == "NCAAM" else "wcbb"
    x = log[(log.league == league) & (log.game_id.astype(str) == r.id) & (log.segment == "Full Game")] if len(log) else log
    lh = line_home(r)
    sd = SD[r.sport]
    bpi = sd * norm.ppf(min(max(r.p_espn, .005), .995)) if r.p_espn == r.p_espn else np.nan
    if len(x):
        x = x.iloc[-1]
        bot, tot = float(x.margin), float(x.total)
        model = f"Bot {r.hab} by {bot:+.1f}" + (f" · ESPN {r.hab} by {bpi:+.1f}" if bpi == bpi else "")
    else:
        bot, tot = bpi, np.nan
        model = f"ESPN {r.hab} by {bpi:+.1f}" if bpi == bpi else "No model"
    if bot != bot:
        return [], model, None
    if lh is None:
        ph = norm.cdf(bot / sd)
        fav, pf = (r.home, ph) if ph >= .5 else (r.away, 1 - ph)
        be = None
        if r.hml is not None and r.aml is not None:
            be = imp(r.hml) if fav == r.home else imp(r.aml)
        return [(f"{fav} moneyline", pf, be, dict())], model, dict(kind="normal", m=bot, sd=sd, t=tot, sdt=14)
    mm = -lh
    ref = bpi if bpi == bpi else bot
    blend = (bot + ref + 2 * mm) / 4
    ph = 1 - norm.cdf((mm - blend) / sd)
    agree = np.sign(bot - mm) == np.sign(ref - mm)
    home_side = bot > mm
    wide = agree and min(abs(bot - mm), abs(ref - mm)) >= 4
    out = [(f"{r.home} {lh:+g}", ph, BE, dict(agree=agree and home_side, wide=wide and home_side)),
           (f"{r.away} {-lh:+g}", 1 - ph, BE, dict(agree=agree and not home_side, wide=wide and not home_side))]
    if r.ou and tot == tot:
        po = 1 - norm.cdf((r.ou - (tot + r.ou) / 2) / 14)
        out += [(f"Over {r.ou:g}", po, BE, dict(agree=True)), (f"Under {r.ou:g}", 1 - po, BE, dict(agree=True))]
    t = (tot + r.ou) / 2 if (r.ou and tot == tot) else tot
    return out, model, dict(kind="normal", m=blend, sd=sd, t=t, sdt=14)


def espn_only(r):
    sd = SD.get(r.sport, 12)
    if r.p_espn != r.p_espn:
        return [], "No model", None
    m = sd * norm.ppf(min(max(r.p_espn, .005), .995))
    model = f"ESPN {r.hab} by {m:+.1f} ({r.p_espn:.0%} to win)"
    lh = line_home(r)
    dist = dict(kind="normal", m=m if lh is None else (m + (-lh)) / 2, sd=sd, t=np.nan, sdt=14)
    if lh is None:
        fav, pf = (r.home, r.p_espn) if r.p_espn >= .5 else (r.away, 1 - r.p_espn)
        return [(f"{fav} moneyline", pf, None, dict())], model, dist
    ph = 1 - norm.cdf((-lh - m) / sd)
    return [(f"{r.home} {lh:+g}", ph, BE, dict(agree=True)), (f"{r.away} {-lh:+g}", 1 - ph, BE, dict(agree=True))], model, dist


NHL_ABBR = {"UTA": "UTAH", "LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "WSH": "WSH"}


def hockey(r, gl):
    x = pd.DataFrame()
    if len(gl):
        hab = {r.hab, NHL_ABBR.get(r.hab, r.hab)}
        aab = {r.aab, NHL_ABBR.get(r.aab, r.aab)}
        x = gl[(gl.date.astype(str) == r.ct.strftime("%Y-%m-%d")) & gl.home.isin(hab) & gl.away.isin(aab)]
    if len(x):
        x = x.iloc[-1]
        lh_, la_ = float(x.exp_home), float(x.exp_away)
        model = f"Bot goals {r.hab} {lh_:.1f} · {r.aab} {la_:.1f}"
    else:
        return [], "No bot projection", None
    M = np.outer(poisson.pmf(range(15), lh_), poisson.pmf(range(15), la_))
    i, j = np.indices(M.shape)
    ph = M[i > j].sum() + M[i == j].sum() * .52
    out = []
    if r.ou:
        po = M[(i + j) > r.ou].sum() + M[(i == j) & (i + j + 1 > r.ou) & (i + j < r.ou)].sum()
        out += [(f"Over {r.ou:g}", po, BE, dict(agree=True)), (f"Under {r.ou:g}", 1 - po, BE, dict(agree=True))]
    if isinstance(r.details, str) and " " in r.details:
        fav, fml = r.details.split()[0], float(r.details.split()[1])
        pf = imp(fml)
        fav_home = fav == r.hab
        dog_be = 1 - pf + .045
        dog, pd_ = (r.away, 1 - ph) if fav_home else (r.home, ph)
        favn, pfm = (r.home, ph) if fav_home else (r.away, 1 - ph)
        out += [(f"{dog} moneyline (about {american(dog_be)})", pd_, dog_be, dict(agree=True)),
                (f"{favn} moneyline ({fml:+.0f})", pfm, pf, dict(agree=True))]
    return out, model, dict(kind="poisson", lh=lh_, la=la_)


# ---------------------------------------------------------------- soccer

def soccer_history(lg, day):
    days = [day - timedelta(d) for d in range(1, 366)]

    def one(d):
        return get(f"{ESPN}/soccer/{lg}/scoreboard?dates={d:%Y%m%d}").get("events", [])

    rows = []
    with cf.ThreadPoolExecutor(32) as ex:
        for evs in ex.map(one, days):
            for e in evs:
                if e["status"]["type"]["state"] != "post":
                    continue
                t = {x["homeAway"]: x for x in e["competitions"][0]["competitors"]}
                rows.append(dict(date=pd.Timestamp(e["date"]), home=t["home"]["team"]["displayName"], away=t["away"]["team"]["displayName"],
                                 hs=int(t["home"]["score"]), as_=int(t["away"]["score"])))
    return pd.DataFrame(rows)


def fit_goals(h, asof, hl=150, alpha=0.004):
    from sklearn.linear_model import PoissonRegressor
    teams = sorted(set(h.home) | set(h.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    X, y, w = [], [], []
    for r in h.itertuples():
        wt = 0.5 ** ((asof - r.date).days / hl)
        for att, de, home, g in [(r.home, r.away, 1, r.hs), (r.away, r.home, 0, r.as_)]:
            v = np.zeros(2 * n + 1)
            v[ix[att]], v[n + ix[de]], v[2 * n] = 1, 1, home
            X.append(v), y.append(g), w.append(wt)
    pr = PoissonRegressor(alpha=alpha, max_iter=3000).fit(np.array(X), np.array(y), sample_weight=np.array(w))
    mh, ma = h.hs.mean(), h.as_.mean()

    def lam(hm, aw):
        out = []
        for att, de, home in [(hm, aw, 1), (aw, hm, 0)]:
            v = np.zeros(2 * n + 1)
            if att in ix:
                v[ix[att]] = 1
            if de in ix:
                v[n + ix[de]] = 1
            v[2 * n] = home
            out.append(float(pr.predict(v[None])[0]))
        return out[0] ** .85 * mh ** .15, out[1] ** .85 * ma ** .15
    return lam


def poly_events(tag, day):
    if not tag:
        return []
    out = []
    lo, hi = (day - timedelta(days=1)).isoformat() + "T00:00:00Z", (day + timedelta(days=2)).isoformat() + "T12:00:00Z"
    for off in range(0, 1000, 100):
        r = get(f"{GAMMA}/events", tag_slug=tag, closed="false", limit=100, offset=off, end_date_min=lo, end_date_max=hi)
        if not isinstance(r, list):
            break
        out += r
        if len(r) < 100:
            break
    keep = []
    for e in out:
        if any(k in (e.get("slug") or "") for k in ("halftime", "exact-score", "first-to", "corners", "player-props", "first-half", "1st-half")):
            continue  # only full-match markets
        st = pd.Timestamp(e.get("startTime") or e.get("endDate") or "2000-01-01T00:00Z")
        if st.tzinfo is None:
            st = st.tz_localize("UTC")
        if abs((st.tz_convert(CT).date() - day).days) <= 1:
            keep.append(e)
    return keep


def soccer_sides(r, xh, xa, events):
    M = np.outer(poisson.pmf(range(12), xh), poisson.pmf(range(12), xa))
    i, j = np.indices(M.shape)
    out = []
    for e in events:
        title = e.get("title", "")
        st = pd.Timestamp(e.get("startTime") or e.get("endDate"))
        if st.tzinfo is None:
            st = st.tz_localize("UTC")
        if abs((st - r.date).total_seconds()) > 3 * 3600 or not side_of(title, r.home, r.away, both=True):
            continue  # the market must name both teams, each by a word of its own (not a shared city)
        for m in e.get("markets", []):
            if m.get("closed"):
                continue
            try:
                o, p = json.loads(m["outcomes"]), [float(v) for v in json.loads(m["outcomePrices"])]
            except Exception:
                continue
            liq = float(m.get("liquidityNum") or 0)
            bid, ask = m.get("bestBid"), m.get("bestAsk")
            if liq < 1500 or (bid and ask and float(ask) - float(bid) > .04):
                continue
            q = m["question"]
            ql = norm_txt(q)
            probs, text = None, {}
            mt = re.search(r"O/U (\d+\.5)$", q)
            if mt:
                line = float(mt.group(1))
                who = q.split(": ", 1)[1].rsplit(" O/U", 1)[0] if ": " in q else ""
                who = "" if who.startswith("O/U") else who
                if "1st" in who or "half" in who.lower():
                    continue
                tot, lab = i + j, "goals"
                if who and " vs" not in who:  # a team total: whichever team it names (spellings differ between sites)
                    sd = side_of(who, r.home, r.away)
                    if sd is None:
                        continue
                    tot, lab = (i, f"{r.home} team goals") if sd == "home" else (j, f"{r.away} team goals")
                po = M[tot > line].sum()
                probs = {"Over": po, "Under": 1 - po}
                text = {"Over": f"Over {line:g} {lab}", "Under": f"Under {line:g} {lab}"}
            elif ql.startswith("will ") and " win" in ql:
                sd = side_of(q, r.home, r.away)
                if sd is None:
                    continue
                pw, nm = (M[i > j].sum(), r.home) if sd == "home" else (M[j > i].sum(), r.away)
                probs = {"Yes": pw, "No": 1 - pw}
                text = {"Yes": f"{nm} to win", "No": f"{nm} not to win (draw or loss)"}
            elif "draw" in ql:
                dr = M[i == j].sum()
                probs = {"Yes": dr, "No": 1 - dr}
                text = {"Yes": "Draw", "No": "No draw (either team wins)"}
            elif q.startswith("Spread"):
                ms = re.search(r"Spread: (.+) \(([-+]\d+\.5)\)", q)
                if not ms:
                    continue
                sp = float(ms.group(2))
                sd = side_of(ms.group(1), r.home, r.away)
                if sd is None:
                    continue
                home_fav = sd == "home"
                pc = M[i + sp > j].sum() if home_fav else M[j + sp > i].sum()
                probs = {o[0]: pc, o[1]: 1 - pc}
                fav, dog = (r.home, r.away) if home_fav else (r.away, r.home)
                text = {o[0]: f"{fav} {sp:+g}", o[1]: f"{dog} {-sp:+g}"}
            if not probs:
                continue
            for k, v in zip(o, p):
                if k in probs and .05 < v < .97:
                    out.append((text[k], probs[k], v, dict(agree=True, market=True)))
    return out


def dist_probs(dist):
    """Functions giving the model's chance of: home winning, home covering a home line, the total going over a line."""
    if dist["kind"] == "poisson":
        M = np.outer(poisson.pmf(range(15), dist["lh"]), poisson.pmf(range(15), dist["la"]))
        i, j = np.indices(M.shape)
        tie = M[i == j].sum()
        win = M[i > j].sum() + tie * .52
        cover = lambda hl: M[(i - j + hl) > 0].sum() + (tie * .52 if hl == 0 else 0)  # hl: points added to home (always .5 lines)
        over = lambda ln: M[(i + j) > ln].sum() + M[(i == j) & (i + j < ln) & (i + j + 1 > ln)].sum()
        return win, cover, over
    m, sd, t, sdt = dist["m"], dist["sd"], dist["t"], dist["sdt"]
    win = norm.cdf(m / sd)
    cover = lambda hl: 1 - norm.cdf((-hl - m) / sd)
    over = (lambda ln: 1 - norm.cdf((ln - t) / sdt)) if t == t else None
    return win, cover, over


def poly_sides(r, dist, events):
    """Every full-game moneyline, spread and total Polymarket lists for this game, priced by the model."""
    if not dist:
        return []
    win, cover, over = dist_probs(dist)
    out = []
    for e in events:
        title = e.get("title", "")
        st = pd.Timestamp(e.get("startTime") or e.get("endDate"))
        if st.tzinfo is None:
            st = st.tz_localize("UTC")
        if abs((st - r.date).total_seconds()) > 4 * 3600 or not (mentions(title, r.home) and mentions(title, r.away)):
            continue
        for mk in e.get("markets", []):
            if mk.get("closed"):
                continue
            q = mk["question"]
            if re.search(r"1H|2H|1st|2nd|half|quarter|period|Q[1-4]|:.*:", q, re.I):
                continue
            try:
                o, p = json.loads(mk["outcomes"]), [float(v) for v in json.loads(mk["outcomePrices"])]
            except Exception:
                continue
            liq = float(mk.get("liquidityNum") or 0)
            bid, ask = mk.get("bestBid"), mk.get("bestAsk")
            if liq < 1000 or (bid and ask and float(ask) - float(bid) > .04) or len(o) != 2:
                continue
            probs = None
            ms = re.match(r"Spread: (.+) \(([-+]\d+\.5)\)$", q)
            mt = re.search(r"O/U (\d+\.5)$", q)
            if ms:
                sp = float(ms.group(2))
                home = mentions(ms.group(1), r.home) and not mentions(ms.group(1), r.away)
                pc = cover(sp) if home else 1 - cover(-sp)
                fav, dog = (r.home, r.away) if home else (r.away, r.home)
                probs = {o[0]: (pc, f"{fav} {sp:+g}"), o[1]: (1 - pc, f"{dog} {-sp:+g}")}
                if r.sport == "NHL":
                    # Favourite -1.5 puck lines are off until about 50 are graded: 6 of 16 won (37.5%) against 66.6%
                    # claimed (Dec 5, 2026). The underdog +1.5 side stays.
                    probs = {k: v for k, v in probs.items() if not v[1].endswith("-1.5")}
            elif mt and over and ": " in q and mentions(q.split(": ")[0], r.home):
                ln = float(mt.group(1))
                po = over(ln)
                probs = {"Over": (po, f"Over {ln:g} total"), "Under": (1 - po, f"Under {ln:g} total")}
            elif set(map(norm_txt, o)) and all(mentions(x, r.home) or mentions(x, r.away) for x in o) and ":" not in q:
                probs = {}
                for x in o:
                    hm = mentions(x, r.home) and not mentions(x, r.away)
                    probs[x] = (win if hm else 1 - win, f"{r.home if hm else r.away} moneyline")
            if not probs:
                continue
            for k, v in zip(o, p):
                if k in probs and .03 < v < .995:
                    out.append((probs[k][1], probs[k][0], v, dict(agree=True, market=True)))
    return out


def anchor(sides):
    """The surest leg Polymarket will put on a slip: priced 90-99%, with the model at least as sure as the market."""
    ok = [c for c in sides if c[2] is not None and ANCHOR[0] <= c[2] < ANCHOR[1] and c[1] >= c[2] + .005]
    if not ok:
        return None
    pick, p, be, _ = max(ok, key=lambda c: (round(c[1], 3), c[1] - c[2]))
    return dict(pick=pick, p=min(round(100 * p, 1), 99.9), mkt=round(100 * be, 1))


def family(text):
    """What kind of line a side is, so the same bet at other lines can be found: a team's spread, or one direction of one total."""
    t = re.sub(r" \(about [^)]*\)| \([-+]\d+\)", "", text)
    m = re.match(r"^(Over|Under) (\d+(?:\.\d+)?)(?: (.*))?$", t)
    if m:
        what = (m.group(3) or "").strip()
        what = "" if what in ("", "total", "goals") else what
        return ("total", m.group(1), what), float(m.group(2))
    m = re.match(r"^(.*) ([-+]\d+(?:\.\d+)?)$", t)
    if m:
        return ("spread", norm_txt(m.group(1)).strip()), float(m.group(2))
    return None, None


RISK_PICK = .60  # a pick the model gives under 60% is a risk pick: worth it on price, but it loses often


def alternatives(pick, p, be, sides, n=5):
    """The same bet at the other lines Polymarket lists: each with the model's chance, its price, whether it is the safer or the
    riskier (bigger payout) version, and whether it is viable on a slip."""
    fam, line = family(pick)
    if not fam:
        return []
    seen, out = set(), []
    for text, q, price, _ in sides:
        f, ln = family(text)
        if f != fam or ln is None or abs(ln - line) < 1e-9 or ln in seen or (fam[0] == "spread" and abs(ln - line) > 10):
            continue
        seen.add(ln)
        if price >= .99:
            slip = "Can't add (99%+)"
        elif q - price >= -.01:
            slip = "Viable" if q >= .35 else "Viable, long shot"
        else:
            slip = "Not viable (no edge)"
        out.append(dict(pick=text, line=ln, p=round(100 * q, 1), mkt=round(100 * price, 1),
                        kind="Risk alternative" if price < be else "Safer alternative", slip=slip))
    out.sort(key=lambda a: abs(a["line"] - line))
    out = sorted(out[:n], key=lambda a: -a["mkt"])
    for a in out:
        a.pop("line")
    return out


# ---------------------------------------------------------------- calls

def call(cands, sport):
    """The best side of a game and its call. Locks need a priced side."""
    if not cands:
        return None
    priced = [c for c in cands if c[2] is not None]
    if not priced:
        pick, p, be, x = max(cands, key=lambda c: c[1])
        return dict(pick=pick, p=p, be=None, tier="Pass", lock=False)
    pick, p, be, x = max(priced, key=lambda c: (c[1] - c[2]) if c[3].get("agree", True) else (c[1] - c[2]) / 3)
    edge = p - be
    agree = x.get("agree", True)
    if x.get("market"):  # soccer, priced against Polymarket's own chance
        tier = "My pick" if edge >= .06 and p >= .6 else ("Lean" if edge >= .025 else "Pass")
    else:
        tier = "My pick" if edge >= .045 and agree else ("Lean" if edge >= .02 else "Pass")
    lock = bool((p >= .80 and be >= .65 and .02 <= edge <= .10) or (x.get("wide") and p >= .62))
    return dict(pick=pick, p=p, be=be, tier=tier, lock=lock)


slate_cache = {}


def build(day):
    d = slate(day)
    slate_cache[day] = d
    print(f"{day}: {len(d)} games on the slate")
    cbb_log = memory("cbb-model-memory", "pred_log.csv.gz")
    nhl_log = memory("nhl-model-memory", "game_log.csv.gz")
    soc_log = memory("soccer-model-memory", "pred_log.csv.gz")
    if len(soc_log):
        soc_log["id"] = soc_log.id.astype(str)
    games = []
    soc_leagues = sorted({s[4:] for s in d.sport if s.startswith("SOC:")})
    poly = {lg: poly_events(SOCCER[lg][1], day) for lg in soc_leagues}
    poly.update({k: poly_events(US_TAG[k], day) for k in set(d.sport) if k in US_TAG})
    fits = {}
    for r in d.itertuples():
        note = ""
        dist, extra = None, []
        if r.sport in ("NCAAM", "NCAAW"):
            cands, model, dist = basketball_cbb(r, cbb_log)
            if not cands or (line_home(r) is None and cands[0][2] is None):
                note = "No line posted yet; a parlay anchor only at a fair price" if cands and cands[0][1] >= .94 else "No line posted yet"
        elif r.sport == "NHL":
            cands, model, dist = hockey(r, nhl_log)
        elif r.sport.startswith("SOC:"):
            lg = r.sport[4:]
            x = soc_log[soc_log.id == r.id] if len(soc_log) else soc_log
            if len(x):
                xh, xa = float(x.iloc[-1].xg_home), float(x.iloc[-1].xg_away)
                src = "bot goals model"
            else:
                if lg not in fits:
                    h = soccer_history(lg, day)
                    fits[lg] = fit_goals(h, pd.Timestamp(day.isoformat(), tz="UTC")) if len(h) > 100 else None
                if fits[lg] is None:
                    continue
                xh, xa = fits[lg](r.home, r.away)
                src = "goals model fit today (new league, untested)"
            cands = soccer_sides(r, xh, xa, poly.get(lg, []))
            extra = cands
            model = f"{SOCCER[lg][0]} · {src}: {r.hab} {xh:.1f}, {r.aab} {xa:.1f}"
            if not cands:
                o = 1 - poisson.cdf(1, xh + xa)
                cands = [("Over 1.5 goals", o, None, dict())]
                note = "Not on Polymarket; no price to compare"
        else:
            cands, model, dist = espn_only(r)
        if r.sport in US_TAG:
            extra = poly_sides(r, dist, poly.get(r.sport, []))
        c = call(cands, r.sport)
        if not c:
            continue
        lbl = LABEL["SOC" if r.sport.startswith("SOC") else r.sport]
        line = (r.details if isinstance(r.details, str) else "") + (f" · O/U {r.ou:g}" if r.ou else "")
        games.append(dict(sport=lbl, t=r.ct.strftime("%-I:%M %p"), m=r.ct.hour * 60 + r.ct.minute, away=r.away, home=r.home, line=line,
                          model=model, pick=c["pick"], p=round(100 * c["p"]), mkt=None if c["be"] is None else round(100 * c["be"]),
                          tier=c["tier"], lock=bool(c["lock"]), note=note, anchor=anchor(extra),
                          risk=bool(c["tier"] == "My pick" and c["p"] < RISK_PICK),
                          alts=alternatives(c["pick"], c["p"], c["be"] if c["be"] is not None else .5, extra)
                          if (c["tier"] in ("My pick", "Lean") or c["lock"]) else []))
    return games, props(day, d, poly.get("NBA", []))


# ---------------------------------------------------------------- player props

PROP_TYPES = {"points": "pts", "rebounds": "reb", "assists": "ast", "threes": "tpm", "steals": "stl", "blocks": "blk"}
PROP_NAME = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "tpm": "3-pointers", "stl": "Steals", "blk": "Blocks",
             "sog": "Shots on goal", "goals": "Goals", "hits": "Hits", "saves": "Saves"}
PROP_TRUST = .08  # a gap over 8 points vs the market is more often a model miss (the NBA bot's own rule)
NHL_PROP_STATS = {"pts", "sog", "goals", "ast"}  # what books post for skaters; 0.5-assist Unders on depth players are not props


def pkey(name):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower())


def nba_prop_prices(events):
    """Live Polymarket NBA player props with a real two-sided book: {(player key, stat, line): (buy Over, buy Under, liquidity)}."""
    out = {}
    for e in events:
        for mk in e.get("markets", []):
            stat = PROP_TYPES.get(mk.get("sportsMarketType"))
            if not stat or mk.get("closed") or mk.get("line") is None:
                continue
            bid, ask, liq = mk.get("bestBid"), mk.get("bestAsk"), float(mk.get("liquidityNum") or 0)
            if bid is None or ask is None or liq < 100 or float(ask) - float(bid) > .10 or float(ask) >= .99 or float(bid) <= .01:
                continue
            out[(pkey(mk["question"].split(":")[0]), stat, float(mk["line"]))] = (float(ask), 1 - float(bid), liq)
    return out


# Props are noisier than game lines, so they get their own viability range, and two checks must agree: the chance the prop hits
# (the bot's distribution, corrected by its graded record) and where the bot's projected number lands against the line.
PROP_VIABLE = (.60, .95)   # a viable prop hits 60%+ (below that it loses too often for a slip; 95%+ is priced 99% or not listed)
PROP_THIN = .55            # 55-60% with the projection on the right side: viable, but thin
CUSHION = {"pts": 1.5, "reb": .75, "ast": .75, "tpm": .4, "stl": .3, "blk": .3, "sog": .4, "goals": .1, "hits": .4, "saves": 1.5,
           # NFL (the NFL bot's own stat names)
           "Pass Yards": 15, "Pass+Rush Yds": 15, "Pass Attempts": 2, "Pass Completions": 1.5, "Pass TDs": .15, "Interceptions": .1,
           "Rush Yards": 6, "Rush Attempts": 1.5, "Receiving Yards": 6, "Receptions": .5, "Targets": .7, "Rush+Rec Yds": 8,
           "Fantasy Score": 2, "Rush+Rec TDs": .1}
NFL_ABBR = {"LA": "LAR", "WAS": "WSH"}  # nflverse -> ESPN


def prop_verdict(text, line, proj, q, price, stat):
    """Is this prop viable on a slip? Needs the hit chance in range AND the projection on the same side of the line."""
    side = "Over" if " Over " in f" {text} " else "Under"
    gap = (proj - line) if side == "Over" else (line - proj)  # how far the projection clears the line on this side
    if price is not None and price >= .99:
        return "Can't add (99%+)", gap
    if gap <= 0:
        return f"Not viable: projection {proj:g} says {'Under' if side == 'Over' else 'Over'}", gap
    if price is not None and q - price < -.01:
        return "Not viable (no edge)", gap
    if PROP_VIABLE[0] <= q < PROP_VIABLE[1] and gap >= CUSHION.get(stat, .5):
        return "Viable", gap
    if q >= PROP_VIABLE[1]:
        return "Viable (near-certain)", gap
    if q >= PROP_THIN:
        return "Viable, thin", gap
    return f"Not viable: only {100 * q:.0f}% to hit", gap


def props(day, d, events, leans=12):
    """Player props for the day's games: NBA against live Polymarket prices (with each prop's other priced lines as alternatives),
    and the strongest model leans where no book price exists (NBA ladder lines and NHL, whose lines are the bot's own)."""
    out = []
    games = {r.id: r for r in d.itertuples()}
    log = memory("nba-model-memory", "prop_log.csv.gz")
    if len(log):
        log["game_id"] = log.game_id.astype(str)
        log = log[log.game_id.isin(games) & log.result.isna()].drop_duplicates(["game_id", "player", "stat", "line"], keep="last")
        prices = nba_prop_prices(events)
        for (gid, player, stat), g in log.groupby(["game_id", "player", "stat"]):
            r = games[gid]
            g = g.sort_values("line")
            lines, pov = g.line.to_numpy(float), g.p_over.to_numpy(float)
            key = pkey(player)
            ladder = []  # every priced side of this player's stat, priced by the model (lines the bot did not log: interpolated)
            for (k, st, ln), (po, pu, liq) in prices.items():
                if k == key and st == stat:
                    q = float(np.interp(ln, lines, pov)) if len(lines) > 1 else float(pov[0])
                    ladder += [(f"Over {ln:g}", ln, q, po), (f"Under {ln:g}", ln, 1 - q, pu)]
            base = dict(sport="NBA", t=r.ct.strftime("%-I:%M %p"), m=r.ct.hour * 60 + r.ct.minute, game=f"{r.aab} at {r.hab}",
                        player=player, stat=PROP_NAME.get(stat, stat), proj=round(float(g.projection.iloc[-1]), 1))
            good = [x for x in ladder if .02 <= x[2] - x[3] <= PROP_TRUST and x[2] >= .5]
            anch = [x for x in ladder if ANCHOR[0] <= x[3] < ANCHOR[1] and x[2] >= x[3] + .005]
            if good or anch:
                text, ln, q, price = max(good, key=lambda x: x[2] - x[3]) if good else max(anch, key=lambda x: x[2])
                edge = q - price
                verdict, gap = prop_verdict(text, ln, base["proj"], q, price, stat)
                tier = "My pick" if edge >= .04 else ("Lean" if edge >= .02 else "Anchor")
                if tier == "My pick" and not verdict.startswith("Viable"):
                    tier = "Lean"  # a pick its own projection contradicts is not a pick
                side = text.split()[0]
                alts = []
                for t2, l2, q2, p2 in sorted(ladder, key=lambda x: abs(x[1] - ln)):
                    if t2.split()[0] != side or l2 == ln or len(alts) >= 4:
                        continue
                    alts.append(dict(pick=f"{player} {t2} {base['stat']}", p=round(100 * q2, 1), mkt=round(100 * p2, 1),
                                     kind="Risk alternative" if p2 < price else "Safer alternative",
                                     slip=prop_verdict(t2, l2, base["proj"], q2, p2, stat)[0]))
                out.append({**base, "pick": f"{player} {text} {base['stat']}", "p": round(100 * q, 1), "mkt": round(100 * price, 1),
                            "tier": tier, "lock": bool(q >= .80 and price >= .65 and .02 <= edge <= .10),
                            "anchor": bool(ANCHOR[0] <= price < ANCHOR[1] and q >= price + .005), "risk": bool(tier == "My pick" and q < RISK_PICK),
                            "priced": True, "verdict": verdict, "agree": bool(gap > 0), "alts": sorted(alts, key=lambda a: -a["mkt"])})
                continue
            # no usable price: the line nearest his projection that the model still calls 68%+ either way
            cands = [(f"Over {l:g}", l, q) for l, q in zip(lines, pov) if q >= .68] + [(f"Under {l:g}", l, 1 - q) for l, q in zip(lines, pov) if 1 - q >= .68]
            cands = [c for c in cands if c[2] <= .90]  # ladder lines far from his number say nothing a slip can use
            cands = [c + (prop_verdict(c[0], c[1], base["proj"], c[2], None, stat)[0],) for c in cands]
            cands = [c for c in cands if c[3].startswith("Viable")]  # the projection has to back the call
            if cands:
                text, ln, q, verdict = min(cands, key=lambda c: abs(c[1] - base["proj"]))
                out.append({**base, "pick": f"{player} {text} {base['stat']}", "p": round(100 * q, 1), "mkt": None, "tier": "Model lean",
                            "lock": False, "anchor": False, "risk": False, "priced": False, "alts": [], "verdict": verdict,
                            "note": "No Polymarket price on this line"})
    nhl = memory("nhl-model-memory", "prop_log.csv.gz")
    gl = memory("nhl-model-memory", "game_log.csv.gz")
    if len(nhl) and len(gl):
        rev = {v: k for k, v in NHL_ABBR.items()}
        gl = gl.drop_duplicates("game_id", keep="last").set_index("game_id")
        by_teams = {(r.aab, r.hab): r for r in d.itertuples() if r.sport == "NHL"}
        nhl = nhl[(nhl.date.astype(str) == day.isoformat()) & nhl.result.isna() & nhl.stat.isin(NHL_PROP_STATS)]
        for x in nhl.drop_duplicates(["game_id", "player", "stat", "line"], keep="last").itertuples():
            if x.game_id not in gl.index:
                continue
            g = gl.loc[x.game_id]
            r = by_teams.get((rev.get(g.away, g.away), rev.get(g.home, g.home))) or by_teams.get((g.away, g.home))
            if r is None or x.p_over < .62 or x.p_over > .95 or (x.stat == "sog" and x.line < 1.5):
                continue
            verdict = prop_verdict(f"Over {x.line:g}", float(x.line), float(x.projection), float(x.p_over), None, x.stat)[0]
            if not verdict.startswith("Viable"):
                continue
            out.append(dict(sport="NHL", t=r.ct.strftime("%-I:%M %p"), m=r.ct.hour * 60 + r.ct.minute, game=f"{r.aab} at {r.hab}",
                            player=x.player, stat=PROP_NAME.get(x.stat, x.stat), proj=round(float(x.projection), 2),
                            pick=f"{x.player} Over {x.line:g} {PROP_NAME.get(x.stat, x.stat)}", p=round(100 * x.p_over, 1), mkt=None,
                            tier="Model lean", lock=False, anchor=False, risk=False, priced=False, alts=[], verdict=verdict,
                            note="The bot's own line, not a book's: check the line in the app"))
    out += nfl_props(d)
    app = app_props(d)
    # where an app line exists for a player and stat, it replaces the Polymarket line or model lean
    have = {(x["sport"], pkey(x["player"]), x["stat"]) for x in app}
    out = [x for x in out if (x["sport"], pkey(x["player"]), x["stat"]) not in have] + app
    priced = [x for x in out if x["priced"]]
    lean = sorted([x for x in out if not x["priced"]], key=lambda x: -x["p"])
    lean = [x for x in lean if x["sport"] == "NBA"][:leans] + [x for x in lean if x["sport"] == "NHL"][:max(4, leans // 2)]
    return sorted(priced + lean, key=lambda x: (x["m"], {"My pick": 0, "Lean": 1, "Anchor": 2, "Model lean": 3}[x["tier"]], -x["p"]))


def nfl_props(d, max_age_h=8):
    """NFL player props the NFL bot priced on Polymarket (nfl-model-memory market_bets, refreshed by each bot run). The bot's
    chance is blended with the market's spread-free price at the weight it learned for props (how far the bot beats the market),
    then the same pick / lean / anchor and viability rules as the NBA props apply."""
    mb = memory("nfl-model-memory", "market_bets.csv.gz")
    pr = memory("nfl-model-memory", "prop_predictions.csv.gz")
    if not len(mb) or not len(pr):
        return []
    games = {(r.aab, r.hab): r for r in d.itertuples() if r.sport == "NFL"}
    mb = mb[(mb.type == "Player Prop") & mb.result.isna() & mb.last_price.notna() & mb.last_prob.notna()].copy()
    seen = pd.to_datetime(mb.last_seen, errors="coerce")
    mb = mb[seen >= seen.max() - pd.Timedelta(hours=max_age_h)]  # dropped from the board since the bot last ran
    if not len(mb):
        return []
    try:
        w = float(json.loads(subprocess.run(["git", "show", "origin/nfl-model-memory:market_weight_player_prop.json"],
                                            capture_output=True, check=True).stdout)["w"])
    except Exception:
        w = .3
    mb["fair"] = fair_price(mb.market_id, mb.last_price)
    mb = mb[mb.liquidity.fillna(0) >= 100]
    mb["q"] = blend(mb.last_prob.clip(.01, .99), mb.fair.clip(.01, .99), w)
    pr = pr.drop_duplicates(["game_id", "player_id", "stat"], keep="last").set_index(["game_id", "player_id", "stat"])
    out = []
    for (gid, pid, stat, dr), g in mb.groupby(["game_id", "s_player", "s_stat", "s_dir"]):
        parts = str(gid).split("_")
        r = games.get((NFL_ABBR.get(parts[2], parts[2]), NFL_ABBR.get(parts[3], parts[3]))) if len(parts) == 4 else None
        if r is None or (gid, pid, stat) not in pr.index:
            continue
        x = pr.loc[(gid, pid, stat)]
        player, proj = str(x.player), round(float(x.projection), 1)
        side = "Over" if dr > 0 else "Under"
        ladder = [(f"{side} {l:g}", float(l), float(q), float(p)) for l, q, p in zip(g.s_line, g.q, g.last_price)
                  if .01 < p < 1]
        good = [y for y in ladder if .02 <= y[2] - y[3] <= PROP_TRUST and y[2] >= .5]
        anch = [y for y in ladder if ANCHOR[0] <= y[3] < ANCHOR[1] and y[2] >= y[3] + .005]
        if not (good or anch):
            continue
        text, ln, q, price = max(good, key=lambda y: y[2] - y[3]) if good else max(anch, key=lambda y: y[2])
        edge = q - price
        verdict, gap = prop_verdict(text, ln, proj, q, price, stat)
        tier = "My pick" if edge >= .04 else ("Lean" if edge >= .02 else "Anchor")
        if tier == "My pick" and not verdict.startswith("Viable"):
            tier = "Lean"
        label = "Anytime TD" if stat == "Rush+Rec TDs" and ln == .5 else stat
        name = lambda t, l: (f"{player} {'scores a TD' if side == 'Over' else 'no TD'}" if label == "Anytime TD" and l == .5
                             else f"{player} {t} {stat}")
        alts = [dict(pick=name(t2, l2), p=round(100 * q2, 1), mkt=round(100 * p2, 1),
                     kind="Risk alternative" if p2 < price else "Safer alternative",
                     slip=prop_verdict(t2, l2, proj, q2, p2, stat)[0])
                for t2, l2, q2, p2 in sorted(ladder, key=lambda y: abs(y[1] - ln)) if l2 != ln][:4]
        out.append(dict(sport="NFL", t=r.ct.strftime("%-I:%M %p"), m=r.ct.hour * 60 + r.ct.minute, game=f"{r.aab} at {r.hab}",
                        player=player, stat=label, proj=proj, pick=name(text, ln), p=round(100 * q, 1), mkt=round(100 * price, 1),
                        tier=tier, lock=bool(q >= .80 and price >= .65 and .02 <= edge <= .10),
                        anchor=bool(ANCHOR[0] <= price < ANCHOR[1] and q >= price + .005),
                        risk=bool(tier == "My pick" and q < RISK_PICK), priced=True, verdict=verdict, agree=bool(gap > 0),
                        alts=sorted(alts, key=lambda a: -a["mkt"])))
    # the NFL board lists hundreds of props: keep each game's best few picks and anchors
    out.sort(key=lambda x: ({"My pick": 0, "Lean": 1, "Anchor": 2}[x["tier"]], -(x["p"] - x["mkt"])))
    per, kept = {}, []
    for x in out:
        k = (x["game"], x["tier"] == "Anchor")
        if per.get(k, 0) < (4 if not k[1] else 2):
            per[k] = per.get(k, 0) + 1
            kept.append(x)
    return kept


APP_BE = .542  # a 6-pick PrizePicks / Underdog Flex pays at this hit rate per leg
APP_ORDER = {"PrizePicks": 0, "Underdog": 1}
COMPARE_APPS = {"ParlayPlay"}  # kept for comparison: listed as alternatives, never the main pick (as core.oddsapi.COMPARE_ONLY)
APP_SRC = (("NBA", "nba-model-memory"), ("NFL", "nfl-model-memory"))


def app_props(d, per_game=5, max_age_h=30):
    """Real pick'em app lines (PrizePicks, Underdog, Pick6; ParlayPlay only as a comparison alternative) with the NBA and NFL bots' Over/Under estimate: each bot
    saves its App Lines tab to its memory branch (app_lines.csv.gz). One line per player and stat (the app whose line the bot
    likes most), the other apps' lines as alternatives, and the same projection check as every other prop. The bar to clear
    is the Flex break-even (54.2% a leg), not a market price."""
    out = []
    by_id = {r.id: r for r in d.itertuples()}
    by_teams = {(r.aab, r.hab): r for r in d.itertuples() if r.sport == "NFL"}
    now = pd.Timestamp.now(tz="UTC")
    for sport, branch in APP_SRC:
        a = memory(branch, "app_lines.csv.gz")
        if not len(a) or "_gid" not in a:
            continue
        tip = pd.to_datetime(a._tip, utc=True, errors="coerce")
        a = a[(tip > now) & (tip < now + pd.Timedelta(hours=max_age_h)) & a.Verdict.isin(["Strong", "Playable"])].copy()
        for gid, g in a.groupby("_gid"):
            if sport == "NBA":
                r = by_id.get(str(gid))
            else:
                parts = str(gid).split("_")
                r = by_teams.get((NFL_ABBR.get(parts[2], parts[2]), NFL_ABBR.get(parts[3], parts[3]))) if len(parts) == 4 else None
            if r is None:
                continue
            rows = []
            for (player, st), x in g.groupby(["Player", "_stat"]):
                x = x.assign(_o=x.App.map(APP_ORDER).fillna(2)).sort_values(["Chance %", "_o"], ascending=[False, True])
                main = x[~x.App.isin(COMPARE_APPS)]
                if not len(main):
                    continue  # only a comparison app posted it: not playable on the user's apps
                b = main.iloc[0]
                stat = PROP_NAME.get(st, st) if sport == "NBA" else st
                q, ln, side, proj = float(b["Chance %"]) / 100, float(b.Line), str(b.Lean), float(b.Projection)
                text = f"{side} {ln:g}"
                verdict, gap = prop_verdict(text, ln, proj, q, None, st)
                if not verdict.startswith("Viable"):
                    continue  # the projection has to back the call, as for every other prop
                tier = "My pick" if q >= .58 else "Lean"
                same = [str(v) for v in main[(main.Line == b.Line) & (main.Lean == b.Lean)].App]  # every played app posting this line
                alts = []
                for _, y in x[(x.Line != b.Line) | (x.Lean != b.Lean)].drop_duplicates(["Line", "Lean"]).iterrows():
                    t2, l2, q2 = f"{y.Lean} {float(y.Line):g}", float(y.Line), float(y["Chance %"]) / 100
                    safer = (l2 < ln) if side == "Over" else (l2 > ln)
                    alts.append(dict(pick=f"{player} {t2} {stat} ({y.App})", p=round(100 * q2, 1), mkt=round(100 * APP_BE, 1),
                                     kind="Safer alternative" if safer else "Risk alternative",
                                     slip=prop_verdict(t2, l2, proj, q2, None, st)[0]))
                rows.append(dict(sport=sport, t=r.ct.strftime("%-I:%M %p"), m=r.ct.hour * 60 + r.ct.minute, game=f"{r.aab} at {r.hab}",
                                 player=player, stat=stat, proj=round(proj, 1), pick=f"{player} {text} {stat} ({', '.join(same)})",
                                 p=round(100 * q, 1), mkt=round(100 * APP_BE, 1), tier=tier, lock=False, anchor=False,
                                 risk=bool(tier == "My pick" and q < RISK_PICK), priced=True, verdict=verdict, agree=bool(gap > 0),
                                 app=", ".join(same), alts=alts[:4]))
            out += sorted(rows, key=lambda z: -z["p"])[:per_game]
    return out


# ---------------------------------------------------------------- Sink or Swim upset alerts

UPSET_SRC = [("NFL", "nfl-model-memory", "upset_log.csv.gz", "upset_model.json", "NFL"),
             ("NBA", "nba-model-memory", "upset_log.csv.gz", "upset_model.json", "NBA"),
             ("NHL", "nhl-model-memory", "upset_log.csv.gz", "upset_model.json", "NHL"),
             ("NCAAM", "cbb-model-memory", "upset_log_cbb.csv.gz", "upset_model_cbb.json", "Men's college hoops"),
             ("NCAAW", "cbb-model-memory", "upset_log_wcbb.csv.gz", "upset_model_wcbb.json", "Women's college hoops"),
             ("SOC", "soccer-model-memory", "upset_log.csv.gz", "upset_model.json", "Soccer")]


def upsets(day, d):
    """Each bot's Sink or Swim upset calls for the day (its upset_log on the memory branch): Upset pick (the bot makes the
    underdog the likelier winner) and Upset watch (a real chance, well above the pre-game number), with each sport's record
    and whether its upset factors beat the pre-game number when checked on a held-out season."""
    rows, trust = [], []
    for key, branch, logf, modf, label in UPSET_SRC:
        log = memory(branch, logf)
        try:
            mod = json.loads(subprocess.run(["git", "show", f"origin/{branch}:{modf}"], capture_output=True, check=True).stdout)
        except Exception:
            mod = {}
        if not len(log):
            continue
        log = log.drop_duplicates("game_id", keep="last")
        graded = log[log.call.notna() & log.call.astype(str).str.startswith("Upset") & log.dog_won.notna()]
        cur = memory(branch, logf.replace("upset_log", "upset_latest"))  # the bot's current calls; the log keeps each game's first
        src = cur if len(cur) else log
        called = src[src.call.notna() & src.call.astype(str).str.startswith("Upset")]
        helped = bool(mod) and mod.get("logloss_with_factors", 9) < mod.get("logloss_pregame", 0)
        trust.append(dict(sport=label, helped=helped, graded=int(len(graded)), won=int(graded.dog_won.sum()) if len(graded) else 0,
                          check=f"{mod.get('flagged_upset_pct')}% upsets in the games it would have called vs {mod.get('flagged_pregame_pct')}% expected"
                          if mod.get("flagged_in_check") else ""))
        days = {day.isoformat()} | ({(day + timedelta(1)).isoformat()} if key == "NBA" else set())  # NBA: next slate too
        today = called[called.date.astype(str).isin(days)]
        sl = d[d.sport.str.startswith(key)] if len(d) else d
        for x in today.itertuples():
            r = None
            if len(sl) and str(x.date) == day.isoformat():  # the slate only covers today
                hit = sl[sl.id == str(x.game_id)]
                if not len(hit):
                    names = lambda z: {z.home, z.away, z.hab, z.aab, NHL_ABBR.get(z.hab), NHL_ABBR.get(z.aab),
                                       {v: k for k, v in NFL_ABBR.items()}.get(z.hab), {v: k for k, v in NFL_ABBR.items()}.get(z.aab)}
                    hit = sl[[{str(x.favourite), str(x.underdog)} <= names(z) or
                              {NHL_ABBR.get(str(x.favourite), str(x.favourite)), NHL_ABBR.get(str(x.underdog), str(x.underdog))} <= names(z)
                              for z in sl.itertuples()]]
                r = hit.iloc[0] if len(hit) else None
            later = str(x.date) != day.isoformat()
            rows.append(dict(sport=label, t="Tomorrow" if later else r.ct.strftime("%-I:%M %p") if r is not None else "", m=r.ct.hour * 60 + r.ct.minute if r is not None else 9999,
                             game=f"{r.away} at {r.home}" if r is not None else f"{x.favourite} vs {x.underdog}",
                             dog=str(x.underdog), fav=str(x.favourite), p=round(100 * float(x.p_dog_bot), 1),
                             base=round(100 * float(x.p_dog_base), 1), call=str(x.call),
                             why=str(x.why) if isinstance(x.why, str) else "", trusted=helped))
    rows.sort(key=lambda z: (z["call"] != "Upset pick", not z["trusted"], z["m"], -z["p"]))
    return dict(rows=rows, trust=trust)


def render(games, day, out, props_=(), ups=None):
    tpl = (HERE / "template.html").read_text()
    data = json.dumps(dict(day=day.isoformat(), weekday=day.strftime("%A"), label=day.strftime("%A, %B %-d"),
                           built=datetime.now(CT).strftime("%-I:%M %p CT %b %-d"), games=games, props=list(props_),
                           upsets=ups or dict(rows=[], trust=[])), ensure_ascii=False).replace("</", "<\\/")
    Path(out).write_text(tpl.replace("/*DATA*/null", data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now(CT).date().isoformat())
    ap.add_argument("--out", default="lineup.html")
    ap.add_argument("--json")
    a = ap.parse_args()
    day = date.fromisoformat(a.date)
    g, pr = build(day)
    up = upsets(day, slate_cache.get(day, pd.DataFrame()))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(games=g, props=pr, upsets=up), indent=1, ensure_ascii=False))
    render(g, day, a.out, pr, up)
    for u in up["rows"]:
        print(f"  upset {u['t']:>8} [{u['call']}{'' if u['trusted'] else ', watch list only'}] {u['dog']} over {u['fav']} ({u['sport']}): {u['p']}% vs {u['base']}%")
    for x in pr:
        print(f"  prop {x['t']:>8} [{x['tier']}{' LOCK' if x['lock'] else ''}] {x['pick']}  {x['p']}%" + (f" vs {x['mkt']}%" if x['mkt'] else "") + f"  proj {x['proj']}  -> {x['verdict']}")
    picks = [x for x in g if x["tier"] == "My pick"]
    print(f"{len(g)} games, {len(picks)} picks, {sum(x['lock'] for x in g)} locks, {sum(bool(x['anchor']) for x in g)} anchors -> {a.out}")
    for x in picks:
        print(f"  {x['t']:>8}  {x['pick']}  ({x['p']}% vs {x['mkt']}%){'  LOCK' if x['lock'] else ''}")
    for x in g:
        for a_ in x["alts"]:
            print(f"    alt [{x['pick']}] {a_['pick']}: {a_['p']}% vs {a_['mkt']}%  {a_['kind']}  {a_['slip']}")
    for x in g:
        if x["anchor"]:
            print(f"  anchor {x['t']:>8}  {x['anchor']['pick']}  ({x['anchor']['p']}% vs {x['anchor']['mkt']}%)  [{x['away']} at {x['home']}]")
