import json
import numpy as np, pandas as pd
from model import Model, load_internationals, load_league, markets

ASOF = pd.Timestamp.today().normalize()
NAME = {'Türkiye': 'Turkey', 'Czechia': 'Czech Republic'}

# Remaining Nations League matchday-6 fixtures (UEFA fixture list), kick-offs CET
NL = """16 Nov|16:00|C3|Faroe Islands|Moldova
16 Nov|16:00|C3|Kazakhstan|Slovakia
16 Nov|18:00|C4|Estonia|Bulgaria
16 Nov|18:00|C4|Iceland|Luxembourg
16 Nov|18:00|D2|Lithuania|Liechtenstein
16 Nov|20:45|A2|Germany|Netherlands
16 Nov|20:45|A2|Greece|Serbia
16 Nov|20:45|B1|North Macedonia|Slovenia
16 Nov|20:45|B1|Switzerland|Scotland
16 Nov|20:45|D1|Gibraltar|Malta
17 Nov|20:45|A4|Denmark|Norway
17 Nov|20:45|A4|Wales|Portugal
17 Nov|20:45|B2|Hungary|Northern Ireland
17 Nov|20:45|B2|Ukraine|Georgia
17 Nov|20:45|B3|Israel|Austria
17 Nov|20:45|B3|Republic of Ireland|Kosovo
17 Nov|20:45|B4|Bosnia and Herzegovina|Romania
17 Nov|20:45|B4|Poland|Sweden"""


def pack_markets(m, home, away, neutral, conf):
    mk = markets(m.matrix(home, away, neutral))
    return {k: (round(float(v), 4) if not isinstance(v, list) else v) for k, v in mk.items()} | {'conf': conf}


def form(df, team, n=5):
    g = df[(df.home == team) | (df.away == team)].tail(n)
    out = []
    for r in g.itertuples():
        gf, ga = (r.hg, r.ag) if r.home == team else (r.ag, r.hg)
        out.append('W' if gf > ga else 'D' if gf == ga else 'L')
    return ''.join(out)


def confidence(m, *teams):
    g = min(m.games[m.idx[t]] if t in m.idx else 0 for t in teams)
    return 'high' if g >= 12 else 'medium' if g >= 6 else 'low'


def ratings(m):
    return {t: [round(float(m.att[i]), 4), round(float(m.dfn[i]), 4)] for t, i in m.idx.items()}


comps = []
extra = pd.read_csv('extra_nov.csv', parse_dates=['date'])
intl = load_internationals(extra)
mi = Model(half_life_days=1095, ridge=0.3, min_date=pd.Timestamp('2012-01-01')).fit(intl, ASOF)
fx = []
for line in NL.splitlines():
    d, t, grp, h, a = line.split('|')
    if pd.Timestamp(f'2026-11-{d[:2]}') < ASOF: continue
    h, a = NAME.get(h, h), NAME.get(a, a)
    fx.append(dict(date=f'2026-11-{d[:2]}', time=t + ' CET', round='Nations League ' + grp, home=h, away=a,
                   form_h=form(intl, h), form_a=form(intl, a),
                   p=pack_markets(mi, h, a, False, confidence(mi, h, a))))
# keep only teams that appear in competitive/European-ish recent play for the custom picker: all teams with weight
comps.append(dict(id='intl', name='International (Nations League)', data_through='2026-11-14', stale=False,
                  stale_note='Includes Nations League results up to 14 Nov 2026. Matches played 15 Nov are not yet included.',
                  mu=float(mi.mu), ha=float(mi.ha), rho=float(mi.rho), neutral_option=True,
                  ratings={t: v for t, v in ratings(mi).items() if mi.games[mi.idx[t]] >= 3},
                  fixtures=fx))

for code, nm in [('en.1', 'Premier League'), ('es.1', 'La Liga'), ('de.1', 'Bundesliga'), ('it.1', 'Serie A'), ('fr.1', 'Ligue 1'), ('bra.1', 'Brasileirão')]:
  try:
      d, f = load_league(code)
      m = Model(half_life_days=240, ridge=1.5).fit(d, ASOF)
      up = f[(f.date >= ASOF) & (f.date < ASOF + pd.Timedelta(days=15))]
      fxl = [dict(date=r.date.strftime('%Y-%m-%d'), time=r.time, round=r.round, home=r.home, away=r.away,
                  form_h=form(d, r.home), form_a=form(d, r.away),
                  p=pack_markets(m, r.home, r.away, False, confidence(m, r.home, r.away))) for r in up.itertuples()]
      comps.append(dict(id=code, name=nm, data_through=d.date.max().strftime('%Y-%m-%d'), stale=bool((ASOF - d.date.max()).days > 10),
                        stale_note=('Live results from football-data.org.' if d.attrs.get('fresh_source') and (ASOF - d.date.max()).days <= 10
                                    else f'Results only go up to {d.date.max():%d %b %Y}. Form since then is not reflected, so treat these with extra caution.'),
                        mu=float(m.mu), ha=float(m.ha), rho=float(m.rho), neutral_option=False,
                        ratings=ratings(m), fixtures=fxl))
  except Exception as e:  # one competition failing must not break the whole site
    print(f'skipping {nm}: {e}')

bt = json.load(open('backtest.json'))
out = dict(generated=ASOF.strftime('%Y-%m-%d'), comps=comps, backtest=bt)
json.dump(out, open('dashboard_data.json', 'w'))
for c in comps[:0]:
    print(c['name'], c['data_through'], len(c['fixtures']), 'fixtures', len(c['ratings']), 'teams', 'ha', round(c['ha'], 3), 'rho', round(c['rho'], 3))
for f in comps[0]['fixtures'][:0]:
    p = f['p']; print(f"{f['home']:>22} v {f['away']:<16} H {p['H']:.2f} D {p['D']:.2f} A {p['A']:.2f} O2.5 {p['O2.5']:.2f} {p['conf']}")
