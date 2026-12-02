"""Rebuild the Match Predictor site.

1. Pull the current season for every competition from football-data.org (needs FD_KEY)
2. Refresh the international results file
3. Re-run the accuracy tests once a week (or with --backtest)
4. Refit the models, predict upcoming fixtures, write site/index.html
"""
import os, sys, json, time, datetime as dt, subprocess, urllib.request, urllib.error

KEY = os.environ.get('FD_KEY')
FULL = '--backtest' in sys.argv
COMPS = [('PL', 'en.1'), ('PD', 'es.1'), ('BL1', 'de.1'), ('SA', 'it.1'), ('FL1', 'fr.1'),
         ('BSA', 'bra.1'), ('DED', 'nl.1'), ('PPL', 'pt.1'), ('CL', 'cl')]


def get(path):
    req = urllib.request.Request('https://api.football-data.org/v4' + path, headers={'X-Auth-Token': KEY})
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(65); continue
            print('  HTTP', e.code, path); return None
        except Exception as e:
            print('  error', e, path); time.sleep(10)
    return None


def season_label(data):
    s = int((data.get('filters') or {}).get('season') or data['matches'][0]['season']['startDate'][:4])
    return f'{s}-{str(s + 1)[2:]}'


def fetch():
    if not KEY:
        print('FD_KEY not set: using the data already in the repo'); return
    try:
        crests = json.load(open('data/crests.json'))
    except FileNotFoundError:
        crests = {}
    for fd, code in COMPS:
        d = get(f'/competitions/{fd}/matches'); time.sleep(6.5)
        if not d or not d.get('matches'):
            continue
        rows = []
        for m in d['matches']:
            for side in ('homeTeam', 'awayTeam'):
                if m[side].get('name') and m[side].get('crest'):
                    crests[m[side]['name']] = m[side]['crest']
            if m['status'] in ('POSTPONED', 'CANCELLED', 'SUSPENDED', 'AWARDED'):
                continue
            u = m['utcDate']
            row = dict(date=u[:10], time=u[11:16] + ' UTC', round=f"Matchday {m.get('matchday')}" if fd != 'CL' else f"{m.get('stage', '')} {m.get('matchday') or ''}".strip(),
                       team1=m['homeTeam']['name'] or 'TBD', team2=m['awayTeam']['name'] or 'TBD')
            ft = (m.get('score') or {}).get('fullTime') or {}
            if m['status'] == 'FINISHED' and ft.get('home') is not None:
                row['score'] = {'ft': [ft['home'], ft['away']]}
            elif not m['homeTeam']['name'] or not m['awayTeam']['name']:
                continue  # knockout draw not made yet
            rows.append(row)
        path = f'data/fd-{season_label(d)}-{code}.json'
        json.dump({'matches': rows}, open(path, 'w'))
        print(f'{fd}: {sum("score" in r for r in rows)} results, {sum("score" not in r for r in rows)} upcoming -> {path}', flush=True)
    t = get('/competitions/CL/teams'); time.sleep(6.5)
    if t:
        areas = json.load(open('data/cl_team_areas.json'))
        areas.update({x['name']: x['area']['name'] for x in t.get('teams', [])})
        json.dump(areas, open('data/cl_team_areas.json', 'w'), indent=0)
        crests.update({x['name']: x['crest'] for x in t.get('teams', []) if x.get('crest')})
    json.dump(crests, open('data/crests.json', 'w'), indent=0, sort_keys=True)
    print(len(crests), 'club crests')


def refresh_internationals():
    url = 'https://raw.githubusercontent.com/martj42/international_results/master/results.csv'
    try:
        urllib.request.urlretrieve(url, 'data/results.csv'); print('international results refreshed')
    except Exception as e:
        print('could not refresh international results:', e)


def backtest_due():
    try:
        b = json.load(open('backtest.json'))
        return FULL or (dt.date.today() - dt.date.fromisoformat(b.get('_date', '2000-01-01'))).days >= 7
    except FileNotFoundError:
        return True


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


if __name__ == '__main__':
    fetch()
    refresh_internationals()
    full = backtest_due()
    if full:
        print('running weekly accuracy tests')
        run('backtest.py')
    os.environ['EURO_BACKTEST'] = '1' if full else '0'
    run('predict.py')
    run('predict_europe.py')
    d = json.load(open('dashboard_data.json'))
    order = {'en.1': 0, 'es.1': 1, 'ucl': 2, 'uel': 3, 'de.1': 4, 'it.1': 5, 'fr.1': 6, 'bra.1': 7, 'intl': 8}
    d['comps'].sort(key=lambda c: (len(c['fixtures']) == 0, order.get(c['id'], 9)))
    try:
        d['crests'] = json.load(open('data/crests.json'))
    except FileNotFoundError:
        d['crests'] = {}
    d['generated'] = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    json.dump(d, open('dashboard_data.json', 'w'))
    os.makedirs('site', exist_ok=True)
    html = open('template.html').read().replace('/*DATA*/', json.dumps(d))
    open('site/index.html', 'w').write(html)
    import shutil
    shutil.copytree('static', 'site', dirs_exist_ok=True)  # app manifest, service worker, icons
    print('built site/index.html,', sum(len(c['fixtures']) for c in d['comps']), 'fixtures')
