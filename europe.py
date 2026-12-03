"""One model for European club football.

Rating of a team = its country's strength + the team's own deviation (both attack and defence).
Domestic leagues tell us how teams rank inside a country; Champions League / Europa League games
between countries tell us how the countries compare. Teams with little data shrink to their country.
"""
import json, glob
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from model import score_matrix, markets

LEAGUE_COUNTRY = {'en.1': 'England', 'es.1': 'Spain', 'de.1': 'Germany', 'it.1': 'Italy', 'fr.1': 'France',
                  'nl.1': 'Netherlands', 'pt.1': 'Portugal'}
COUNTRY_ALIAS = {'Czechia': 'Czech Republic', 'Monaco': 'France'}
EL_MAP = {'Sparta Praha': 'AC Sparta Praha', 'Celta': 'RC Celta de Vigo', 'Milan': 'AC Milan', 'Benfica': 'Sport Lisboa e Benfica',
          'Leverkusen': 'Bayer 04 Leverkusen', 'GNK Dinamo': 'GNK Dinamo Zagreb', 'Olympiacos': 'PAE Olympiakos SFP',
          'Lyon': 'Olympique Lyonnais', 'Sturm Graz': 'SK Sturm Graz', 'Rennes': 'Stade Rennais FC 1901', 'Sunderland': 'Sunderland AFC',
          'AZ Alkmaar': 'AZ', 'Hoffenheim': 'TSG 1899 Hoffenheim', 'Salzburg': 'FC Red Bull Salzburg', 'Marseille': 'Olympique de Marseille',
          'Celtic': 'Celtic FC', 'Crystal Palace': 'Crystal Palace FC', 'Union SG': 'Royale Union Saint-Gilloise', 'Juventus': 'Juventus FC',
          'N.E.C. Nijmegen': 'NEC', 'Real Sociedad': 'Real Sociedad de Fútbol', 'Bournemouth': 'AFC Bournemouth'}


def load_all():
    rows, country, fixtures = [], {}, []
    def add(path, comp):
        for m in json.load(open(path))['matches']:
            s = m.get('score')
            if isinstance(s, dict) and s.get('ft'):
                rows.append(dict(date=m['date'], home=m['team1'], away=m['team2'], hg=s['ft'][0], ag=s['ft'][1], comp=comp))
            elif comp == 'CL':
                fixtures.append(dict(comp='Champions League', date=m['date'], time=m['time'], home=m['team1'], away=m['team2']))
    for code, c in LEAGUE_COUNTRY.items():
        for f in sorted(glob.glob(f'data/fd-20*-{code}.json')):
            add(f, code)
            for m in json.load(open(f))['matches']:
                country[m['team1']] = c; country[m['team2']] = c
    for f in sorted(glob.glob('data/fd-20*-cl.json')):
        add(f, 'CL')
    for t, c in json.load(open('data/cl_team_areas.json')).items():
        country.setdefault(t, COUNTRY_ALIAS.get(c, c))
    el = pd.read_csv('data/el_2026.csv')
    for t, c in json.load(open('data/el_countries.json')).items():
        country.setdefault(EL_MAP.get(t, t), COUNTRY_ALIAS.get(c, c))
    for r in el.itertuples():
        h, a = EL_MAP.get(r.home, r.home), EL_MAP.get(r.away, r.away)
        if pd.notna(r.hg):
            rows.append(dict(date=r.date, home=h, away=a, hg=int(r.hg), ag=int(r.ag), comp='EL'))
        else:
            fixtures.append(dict(comp='Europa League', date=r.date, time=r.time + ' UTC', home=h, away=a, el_name=(r.home, r.away)))
    d = pd.DataFrame(rows); d['date'] = pd.to_datetime(d.date)
    d = d.drop_duplicates(subset=['date', 'home', 'away']).sort_values('date').reset_index(drop=True)
    missing = (set(d.home) | set(d.away)) - set(country)
    for t in missing: country[t] = 'Other'
    fx = pd.DataFrame(fixtures, columns=['comp', 'date', 'time', 'home', 'away', 'el_name']); fx['date'] = pd.to_datetime(fx.date)
    return d, country, fx


class EuroModel:
    def __init__(self, half_life=300, ridge_team=1.5, ridge_country=0.05, euro_weight=1.5):
        self.hl, self.rt, self.rc, self.ew = half_life, ridge_team, ridge_country, euro_weight

    def fit(self, df, country, asof):
        df = df[df.date < asof]
        w = np.exp(-np.log(2) * (asof - df.date).dt.days.values / self.hl)
        w = w * np.where(df.comp.isin(['CL', 'EL']), self.ew, 1.0)  # cross-country games carry the country comparison
        teams = sorted(set(df.home) | set(df.away)); ti = {t: i for i, t in enumerate(teams)}
        cs = sorted({country[t] for t in teams}); ci = {c: i for i, c in enumerate(cs)}
        n, m = len(teams), len(cs)
        h = df.home.map(ti).values; a = df.away.map(ti).values
        tc = np.array([ci[country[t]] for t in teams]); hc, ac = tc[h], tc[a]
        hg = df.hg.values.astype(float); ag = df.ag.values.astype(float)
        eu = df.comp.isin(['CL', 'EL']).values.astype(float)

        def unpack(p):
            return p[0] + p[-1] * 0, p[1], p[2:2+n], p[2+n:2+2*n], p[2+2*n:2+2*n+m], p[2+2*n+m:-1]

        def nll(p):
            mu, ha, at, dt, ac_, dc = unpack(p); me = p[-1]
            lh = mu + me*eu + ac_[hc] + at[h] - dc[ac] - dt[a] + ha
            la = mu + me*eu + ac_[ac] + at[a] - dc[hc] - dt[h]
            eh, ea = np.exp(lh), np.exp(la)
            f = np.sum(w * (eh - hg*lh + ea - ag*la)) + self.rt*(at@at + dt@dt) + self.rc*(ac_@ac_ + dc@dc)
            rh, ra = w*(eh-hg), w*(ea-ag)
            g = np.zeros_like(p); g[0] = rh.sum()+ra.sum(); g[1] = rh.sum()
            g[2:2+n] = np.bincount(h, rh, n) + np.bincount(a, ra, n) + 2*self.rt*at
            g[2+n:2+2*n] = -np.bincount(a, rh, n) - np.bincount(h, ra, n) + 2*self.rt*dt
            g[2+2*n:2+2*n+m] = np.bincount(hc, rh, m) + np.bincount(ac, ra, m) + 2*self.rc*ac_
            g[2+2*n+m:-1] = -np.bincount(ac, rh, m) - np.bincount(hc, ra, m) + 2*self.rc*dc
            g[-1] = ((rh + ra) * eu).sum()
            return f, g
        p0 = np.zeros(3+2*n+2*m); p0[0] = 0.3; p0[1] = 0.2
        p = minimize(nll, p0, jac=True, method='L-BFGS-B').x
        self.mu, self.ha, at, dt, ac_, dc = unpack(p); self.me = p[-1]
        self.ti, self.ci, self.country = ti, ci, country
        self.at, self.dt, self.ac, self.dc = at, dt, ac_, dc
        self.games = np.bincount(h, w, n) + np.bincount(a, w, n)
        # low-score correction
        lh = np.exp(self.mu + self.me*eu + ac_[hc] + at[h] - dc[ac] - dt[a] + self.ha); la = np.exp(self.mu + self.me*eu + ac_[ac] + at[a] - dc[hc] - dt[h])
        def rho_nll(r):
            t = np.ones_like(lh)
            for (x, y, val) in [(0, 0, 1-lh*la*r), (0, 1, 1+lh*r), (1, 0, 1+la*r), (1, 1, np.full_like(lh, 1-r))]:
                mk = (hg == x) & (ag == y); t[mk] = val[mk]
            return 1e12 if np.any(t <= 0) else -np.sum(w*np.log(t))
        self.rho = minimize_scalar(rho_nll, bounds=(-0.2, 0.2), method='bounded').x
        return self

    def rating(self, t):
        c = self.ci.get(self.country.get(t, 'Other'))
        cat = self.ac[c] if c is not None else (self.ac.min())  # unknown country: weakest known level
        cdf = self.dc[c] if c is not None else (self.dc.min())
        i = self.ti.get(t)
        return cat + (self.at[i] if i is not None else 0), cdf + (self.dt[i] if i is not None else 0)

    def lambdas(self, home, away):
        ah, dh = self.rating(home); aa, da = self.rating(away)
        return np.exp(self.mu + self.me + ah - da + self.ha), np.exp(self.mu + self.me + aa - dh)

    def markets(self, home, away):
        return markets(score_matrix(*self.lambdas(home, away), self.rho))

    def conf(self, home, away):
        g = min(self.games[self.ti[t]] if t in self.ti else 0 for t in (home, away))
        return 'high' if g >= 12 else 'medium' if g >= 5 else 'low'
