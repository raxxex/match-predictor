"""Dixon-Coles style Poisson model with time decay.

log(lambda_home) = mu + att[h] - dfn[a] + home_adv * (not neutral)
log(lambda_away) = mu + att[a] - dfn[h]
Weighted Poisson likelihood with ridge penalty; rho (low-score correction) fitted after.
"""
import json, glob
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MAXG = 10


def load_internationals(extra=None):
    d = pd.read_csv('data/results.csv', parse_dates=['date'])
    if extra is not None:
        d = pd.concat([d, extra], ignore_index=True)
    d = d.dropna(subset=['home_score', 'away_score'])
    d = d.rename(columns={'home_team': 'home', 'away_team': 'away', 'home_score': 'hg', 'away_score': 'ag'})
    d['hg'] = d.hg.astype(int); d['ag'] = d.ag.astype(int)
    d['neutral'] = d.neutral.astype(bool)
    # friendlies are weaker evidence (rotated squads, low effort)
    d['tw'] = np.where(d.tournament == 'Friendly', 0.6, 1.0)
    return d[['date', 'home', 'away', 'hg', 'ag', 'neutral', 'tw', 'tournament']].sort_values('date').reset_index(drop=True)


def _norm(name):
    import unicodedata, re
    n = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r"\b(fc|afc|cf|sc|ac|as|ssc|rc|cd|ud|sd|rcd|ss|us|sv|vfb|vfl|tsg|bsc|osc|ogc|club|de|calcio|football|futbol|1\.)\b", ' ', n)
    return re.sub(r'[^a-z0-9]', '', n)


def load_league(code):
    """Results + fixtures for one league. Per season, football-data.org files (data/fd-*) win over openfootball."""
    files = {}
    for f in sorted(glob.glob(f'data/20*-{code}.json')):
        files[f.split('/')[-1][:7]] = f
    fd_files = sorted(glob.glob(f'data/fd-20*-{code}.json'))
    for f in fd_files:
        files[f.split('/')[-1][3:10]] = f
    canon = {}
    for f in fd_files:
        for m in json.load(open(f))['matches']:
            for t in (m['team1'], m['team2']):
                canon.setdefault(_norm(t), t)
    name = lambda t: canon.get(_norm(t), t)
    rows, fixtures = [], []
    for season in sorted(files):
        for m in json.load(open(files[season]))['matches']:
            s = m.get('score')
            if isinstance(s, list) and len(s) == 2:  # openfootball stores 0-0 results as a bare list
                s = {'ft': s}
            h, a = name(m['team1']), name(m['team2'])
            if isinstance(s, dict) and s.get('ft'):
                rows.append(dict(date=m['date'], home=h, away=a, hg=s['ft'][0], ag=s['ft'][1]))
            elif s is None or s == {}:
                fixtures.append(dict(date=m['date'], time=m.get('time', ''), round=m.get('round', ''), home=h, away=a))
    d = pd.DataFrame(rows); d['date'] = pd.to_datetime(d.date)
    d['neutral'] = False; d['tw'] = 1.0
    fx = pd.DataFrame(fixtures, columns=['date', 'time', 'round', 'home', 'away']); fx['date'] = pd.to_datetime(fx.date)  # may be empty (season over)
    d.attrs['fresh_source'] = bool(fd_files)
    return d.sort_values('date').reset_index(drop=True), fx


class Model:
    def __init__(self, half_life_days=730, ridge=1.0, min_date=None):
        self.hl, self.ridge, self.min_date = half_life_days, ridge, min_date

    def fit(self, df, asof):
        df = df[df.date < asof]
        if self.min_date is not None:
            df = df[df.date >= self.min_date]
        age = (asof - df.date).dt.days.values
        w = np.exp(-np.log(2) * age / self.hl) * df.tw.values
        keep = w > 1e-3
        df, w = df[keep], w[keep]
        teams = sorted(set(df.home) | set(df.away))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = df.home.map(idx).values; a = df.away.map(idx).values
        hg = df.hg.values.astype(float); ag = df.ag.values.astype(float)
        homef = (~df.neutral.values).astype(float)
        lam_r = self.ridge

        def nll(p):
            mu, ha = p[0], p[1]; att = p[2:2 + n]; dfn = p[2 + n:]
            lh = mu + att[h] - dfn[a] + ha * homef
            la = mu + att[a] - dfn[h]
            eh, ea = np.exp(lh), np.exp(la)
            f = np.sum(w * (eh - hg * lh + ea - ag * la)) + lam_r * (att @ att + dfn @ dfn)
            rh = w * (eh - hg); ra = w * (ea - ag)
            g = np.zeros_like(p)
            g[0] = rh.sum() + ra.sum(); g[1] = (rh * homef).sum()
            gatt = np.bincount(h, rh, n) + np.bincount(a, ra, n) + 2 * lam_r * att
            gdef = -np.bincount(a, rh, n) - np.bincount(h, ra, n) + 2 * lam_r * dfn
            g[2:2 + n] = gatt; g[2 + n:] = gdef
            return f, g

        p0 = np.zeros(2 + 2 * n); p0[0] = np.log(max(df.hg.mean(), 0.5)); p0[1] = 0.2
        r = minimize(nll, p0, jac=True, method='L-BFGS-B')
        p = r.x
        self.teams, self.idx = teams, idx
        self.mu, self.ha = p[0], p[1]
        self.att, self.dfn = p[2:2 + n], p[2 + n:]
        # games played (weighted) as a confidence measure
        self.games = np.bincount(h, w, n) + np.bincount(a, w, n)
        # fit rho on the same weighted data
        lh = np.exp(self.mu + self.att[h] - self.dfn[a] + self.ha * homef)
        la = np.exp(self.mu + self.att[a] - self.dfn[h])

        def rho_nll(rho):
            t = np.ones_like(lh)
            m00 = (hg == 0) & (ag == 0); m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0); m11 = (hg == 1) & (ag == 1)
            t[m00] = 1 - lh[m00] * la[m00] * rho; t[m01] = 1 + lh[m01] * rho
            t[m10] = 1 + la[m10] * rho; t[m11] = 1 - rho
            if np.any(t <= 0): return 1e12
            return -np.sum(w * np.log(t))
        self.rho = minimize_scalar(rho_nll, bounds=(-0.25, 0.25), method='bounded').x
        return self

    def lambdas(self, home, away, neutral=False):
        ih, ia = self.idx.get(home), self.idx.get(away)
        ah = self.att[ih] if ih is not None else 0; dh = self.dfn[ih] if ih is not None else 0
        aa = self.att[ia] if ia is not None else 0; da = self.dfn[ia] if ia is not None else 0
        lh = np.exp(self.mu + ah - da + (0 if neutral else self.ha))
        la = np.exp(self.mu + aa - dh)
        return lh, la

    def matrix(self, home, away, neutral=False):
        return score_matrix(*self.lambdas(home, away, neutral), self.rho)


def score_matrix(lh, la, rho):
    g = np.arange(MAXG + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    M[0, 0] *= 1 - lh * la * rho; M[0, 1] *= 1 + lh * rho
    M[1, 0] *= 1 + la * rho; M[1, 1] *= 1 - rho
    return M / M.sum()


def markets(M):
    g = np.arange(M.shape[0]); tot = g[:, None] + g[None, :]
    H = np.tril(M, -1).sum(); D = np.trace(M); A = np.triu(M, 1).sum()
    out = dict(H=H, D=D, A=A, HD=H + D, DA=D + A, HA=H + A,
               BTTS=M[1:, 1:].sum())
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f'O{line}'] = M[tot > line].sum()
    out['xg_h'] = (M.sum(1) * g).sum(); out['xg_a'] = (M.sum(0) * g).sum()
    flat = [(M[i, j], i, j) for i in range(6) for j in range(6)]
    out['scores'] = [[int(i), int(j), float(p)] for p, i, j in sorted(flat, reverse=True)[:5]]
    return out
