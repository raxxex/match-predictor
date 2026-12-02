import sys, json, time
import numpy as np, pandas as pd
from model import Model, load_internationals, load_league, markets

def walk_forward(df, start, end, step_days, model_kw, filt=None):
    recs = []
    t = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while t < end:
        t2 = t + pd.Timedelta(days=step_days)
        test = df[(df.date >= t) & (df.date < t2)]
        if filt is not None: test = test[filt(test)]
        if len(test):
            m = Model(**model_kw).fit(df, t)
            for r in test.itertuples():
                if r.home not in m.idx or r.away not in m.idx: continue
                # skip teams with very little weighted history
                if min(m.games[m.idx[r.home]], m.games[m.idx[r.away]]) < 3: continue
                mk = markets(m.matrix(r.home, r.away, r.neutral))
                res = 'H' if r.hg > r.ag else 'D' if r.hg == r.ag else 'A'
                tot = r.hg + r.ag
                recs.append(dict(date=r.date, home=r.home, away=r.away, hg=r.hg, ag=r.ag, res=res,
                                 comp=getattr(r, 'tournament', ''),
                                 pH=mk['H'], pD=mk['D'], pA=mk['A'],
                                 pO15=mk['O1.5'], pO25=mk['O2.5'], pO35=mk['O3.5'], pBTTS=mk['BTTS'],
                                 o15=tot > 1.5, o25=tot > 2.5, o35=tot > 3.5, btts=(r.hg > 0 and r.ag > 0)))
        t = t2
    return pd.DataFrame(recs)

def summarize(r, name):
    out = {'name': name, 'n': int(len(r))}
    P = r[['pH', 'pD', 'pA']].values
    y = np.stack([(r.res == k).values for k in 'HDA'], 1)
    out['acc_1x2'] = float((P.argmax(1) == y.argmax(1)).mean())
    out['logloss_1x2'] = float(-np.log((P * y).sum(1).clip(1e-9)).mean())
    base = y.mean(0)
    out['logloss_base'] = float(-np.log((base * y).sum(1)).mean())
    out['brier_1x2'] = float(((P - y) ** 2).sum(1).mean())
    out['brier_base'] = float(((base - y) ** 2).sum(1).mean())
    out['acc_o25'] = float(((r.pO25 > .5) == r.o25).mean())
    out['base_o25'] = float(max(r.o25.mean(), 1 - r.o25.mean()))
    out['acc_btts'] = float(((r.pBTTS > .5) == r.btts).mean())
    out['base_btts'] = float(max(r.btts.mean(), 1 - r.btts.mean()))
    # "safest pick per match": highest-probability selection among the markets the dashboard offers
    cands = {
        'Home': (r.pH, r.res == 'H'), 'Draw': (r.pD, r.res == 'D'), 'Away': (r.pA, r.res == 'A'),
        '1X': (r.pH + r.pD, r.res != 'A'), 'X2': (r.pD + r.pA, r.res != 'H'), '12': (r.pH + r.pA, r.res != 'D'),
        'Over 1.5': (r.pO15, r.o15), 'Under 1.5': (1 - r.pO15, ~r.o15),
        'Over 2.5': (r.pO25, r.o25), 'Under 2.5': (1 - r.pO25, ~r.o25),
        'Over 3.5': (r.pO35, r.o35), 'Under 3.5': (1 - r.pO35, ~r.o35),
    }
    # calibration across ALL selections (each market, each match)
    allp = np.concatenate([v[0].values for v in cands.values()])
    allh = np.concatenate([v[1].values for v in cands.values()]).astype(float)
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (allp >= lo) & (allp < hi)
        if m.sum() >= 20:
            cal.append(dict(bin=f'{int(lo*100)}–{int(hi*100)}%', n=int(m.sum()), predicted=float(allp[m].mean()), actual=float(allh[m].mean())))
    out['calibration'] = cal
    # 1X2 favourite calibration
    fav = P.max(1); hitf = (P.argmax(1) == y.argmax(1))
    cal2 = []
    for lo, hi in [(0.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.0)]:
        m = (fav >= lo) & (fav < hi)
        if m.sum() >= 20:
            cal2.append(dict(bin=f'{int(lo*100)}–{int(hi*100)}%', n=int(m.sum()), predicted=float(fav[m].mean()), actual=float(hitf[m].mean())))
    out['fav_calibration'] = cal2
    # simulated "safe 5-fold": take the 5 most confident picks each window... simpler: hit rate of picks >=80%
    m80 = allp >= 0.8
    out['picks80_n'] = int(m80.sum()); out['picks80_pred'] = float(allp[m80].mean()); out['picks80_hit'] = float(allh[m80].mean())
    return out

if __name__ == '__main__':
    t0 = time.time()
    results = {}
    extra = pd.read_csv('extra_nov.csv', parse_dates=['date'])
    intl = load_internationals(extra)
    kw = dict(half_life_days=1095, ridge=0.3, min_date=pd.Timestamp('2012-01-01'))
    r = walk_forward(intl, '2023-01-01', str(pd.Timestamp.today().date()), 30, kw)
    r.to_csv('bt_intl.csv', index=False)
    results['intl_all'] = summarize(r, 'Internationals (all)')
    results['intl_comp'] = summarize(r[r.comp != 'Friendly'], 'Internationals (competitive)')
    print('intl done', time.time() - t0, flush=True)
    allc = []
    for code, nm in [('en.1', 'Premier League'), ('es.1', 'La Liga'), ('de.1', 'Bundesliga'), ('it.1', 'Serie A'), ('fr.1', 'Ligue 1')]:
        d, _ = load_league(code)
        rr = walk_forward(d, '2024-09-15', str(pd.Timestamp.today().date()), 14, dict(half_life_days=240, ridge=1.5))
        rr['league'] = nm; allc.append(rr)
    clubs = pd.concat(allc); clubs.to_csv('bt_clubs.csv', index=False)
    results['clubs'] = summarize(clubs, 'Top-5 leagues (since Sep 2024)')
    d, _ = load_league('bra.1')
    rb = walk_forward(d, '2025-05-01', str(pd.Timestamp.today().date()), 14, dict(half_life_days=240, ridge=1.5))
    results['bra'] = summarize(rb, 'Brasileirão (since May 2025)')
    results['_date'] = str(pd.Timestamp.today().date())
    print('clubs done', time.time() - t0)
    json.dump(results, open('backtest.json', 'w'), indent=1, default=str)
    for k, v in results.items():
        if not isinstance(v, dict): continue
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ('calibration', 'fav_calibration')})
        for c in v['calibration']: print('   ', c)
