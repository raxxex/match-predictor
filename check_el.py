"""Validate data/el_2026.csv before committing. Exit code 1 means something must be fixed.

Usage: python check_el.py            -> checks + prints the league-phase table (compare with a published table)
"""
import sys, json, pandas as pd

el = pd.read_csv('data/el_2026.csv')
countries = json.load(open('data/el_countries.json'))
ok = True

def fail(msg):
    global ok; ok = False; print('PROBLEM:', msg)

need = ['md', 'date', 'home', 'hg', 'ag', 'away', 'time']
if list(el.columns) != need:
    fail(f'columns must be exactly {need}, got {list(el.columns)}')
unknown = sorted((set(el.home) | set(el.away)) - set(countries))
if unknown:
    fail(f'team names not in data/el_countries.json (add them with their country, or fix the spelling): {unknown}')
dups = el[el.duplicated(['date', 'home', 'away'], keep=False)]
if len(dups):
    fail(f'duplicate rows:\n{dups}')
played = el.dropna(subset=['hg', 'ag'])
if ((played.hg < 0) | (played.ag < 0)).any() or (played.hg % 1 != 0).any():
    fail('scores must be whole numbers >= 0')
future = el[el.hg.isna()]
badtime = future[~future.time.astype(str).str.fullmatch(r'\d{2}:\d{2}')]
if len(badtime):
    fail(f'upcoming fixtures need a UTC kick-off time HH:MM:\n{badtime}')
try:
    pd.to_datetime(el.date, format='%Y-%m-%d')
except Exception as e:
    fail(f'dates must be YYYY-MM-DD: {e}')

print('rows per matchday (played / upcoming):')
for md, g in el.groupby('md', sort=False):
    print(f'  {md}: {g.hg.notna().sum()} played, {g.hg.isna().sum()} upcoming')

# league-phase table, to compare against UEFA/ESPN standings
lp = played[played.md.astype(str).str.fullmatch(r'[1-8]')]
tab = {}
for r in lp.itertuples():
    for t, gf, ga in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
        p, w, d, l, f, a, pts = tab.get(t, (0,)*7)
        res = (gf > ga, gf == ga, gf < ga)
        tab[t] = (p+1, w+res[0], d+res[1], l+res[2], f+gf, a+ga, pts + 3*res[0] + res[1])
rows = sorted(tab.items(), key=lambda kv: (-kv[1][6], -(kv[1][4]-kv[1][5]), -kv[1][4]))
print('\nleague phase table (P W D L GF GA Pts):')
for i, (t, v) in enumerate(rows, 1):
    print(f'  {i:2d} {t:<20} ' + ' '.join(f'{x:>3}' for x in v))

try:
    from europe import load_all
    d, country, fx = load_all()
    print(f"\nmodel loader OK: {int((d.comp == 'EL').sum())} EL results, {int((fx.comp == 'Europa League').sum())} EL fixtures")
except Exception as e:
    fail(f'model loader failed: {e}')

print('\nRESULT:', 'OK' if ok else 'FIX THE PROBLEMS ABOVE')
sys.exit(0 if ok else 1)
