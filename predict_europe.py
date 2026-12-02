import json, numpy as np, pandas as pd
from europe import load_all, EuroModel, EL_MAP
from backtest import summarize
from predict import form
KW = dict(ridge_team=5, ridge_country=8)
ASOF = pd.Timestamp.today().normalize()
d, country, fx = load_all()
# walk-forward test on European games (same metrics as the other competitions); weekly in CI
import os
stored = json.load(open('backtest.json'))
reuse = os.environ.get('EURO_BACKTEST') == '0' and 'euro' in stored
test = d[d.comp.isin(['CL','EL']) & (d.date >= '2025-09-01')]
recs = []; t = pd.Timestamp('2025-09-01')
while t < ASOF and not reuse:
    t2 = t + pd.Timedelta(days=21); blk = test[(test.date >= t) & (test.date < t2)]
    if len(blk):
        m = EuroModel(**KW).fit(d, country, t)
        for r in blk.itertuples():
            mk = m.markets(r.home, r.away); res = 'H' if r.hg > r.ag else 'D' if r.hg == r.ag else 'A'; tot = r.hg + r.ag
            recs.append(dict(res=res, comp='', pH=mk['H'], pD=mk['D'], pA=mk['A'], pO15=mk['O1.5'], pO25=mk['O2.5'], pO35=mk['O3.5'], pBTTS=mk['BTTS'],
                             o15=tot > 1.5, o25=tot > 2.5, o35=tot > 3.5, btts=(r.hg > 0 and r.ag > 0)))
    t = t2
if reuse:
    bt = stored['euro']
else:
    bt = summarize(pd.DataFrame(recs), 'Champions League & Europa League (since Sep 2025)')
    stored['euro'] = bt; json.dump(stored, open('backtest.json', 'w'), indent=1, default=str)
m = EuroModel(**KW).fit(d, country, ASOF)
inv = {v: k for k, v in EL_MAP.items()}
data = json.load(open('dashboard_data.json'))
data['comps'] = [c for c in data['comps'] if c['id'] not in ('ucl', 'uel')]
for cid, name in [('ucl', 'Champions League'), ('uel', 'Europa League')]:
    f = fx[(fx.comp == name) & (fx.date >= ASOF) & (fx.date < ASOF + pd.Timedelta(days=10))].sort_values(['date', 'time'])
    teams = sorted(set(fx[fx.comp == name].home) | set(fx[fx.comp == name].away) | set(d[d.comp == ('CL' if cid == 'ucl' else 'EL')].pipe(lambda x: list(x.home) + list(x.away))))
    out = []
    for r in f.itertuples():
        mk = m.markets(r.home, r.away)
        p = {k: (round(float(v), 4) if not isinstance(v, list) else v) for k, v in mk.items()} | {'conf': m.conf(r.home, r.away)}
        out.append(dict(date=r.date.strftime('%Y-%m-%d'), time=r.time, round=name + ' · matchday 5', home=r.home, away=r.away,
                        form_h=form(d, r.home), form_a=form(d, r.away), p=p))
    ratings = {}
    for tm in teams:
        a_, d_ = m.rating(tm); ratings[tm] = [round(float(a_), 4), round(float(d_), 4)]
    data['comps'].append(dict(id=cid, name=name, data_through=d.date.max().strftime('%Y-%m-%d'), stale=False,
        stale_note='One model across Europe: domestic leagues rank clubs within each country, and European games compare the countries. Clubs from smaller leagues have less data, so check the confidence tag.',
        mu=float(m.mu + m.me), ha=float(m.ha), rho=float(m.rho), neutral_option=False, ratings=ratings, fixtures=out))
    print(name, len(out), 'fixtures')
    for o in out:
        p = o['p']; print(f"  {o['date']} {o['time']:>9} {o['home'][:24]:>24} v {o['away'][:24]:<24} H{p['H']:.2f} D{p['D']:.2f} A{p['A']:.2f} O2.5 {p['O2.5']:.2f} BTTS {p['BTTS']:.2f} {p['conf']}")
data['backtest']['euro'] = bt
data['generated'] = ASOF.strftime('%Y-%m-%d')
json.dump(data, open('dashboard_data.json', 'w'))
print('euro goal boost', round(m.me,3)); print('country strength (attack, defence):', sorted([(c, round(m.ac[i], 2), round(m.dc[i], 2)) for c, i in m.ci.items()], key=lambda x: -(x[1] + x[2]))[:12])
