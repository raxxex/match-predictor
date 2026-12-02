# Match Predictor

Football match probabilities (win/draw/win, double chance, over/under, both teams to score) from a Dixon-Coles Poisson model fitted to historical results. GitHub Actions rebuilds the site every 6 hours and publishes it with GitHub Pages.

**Site:** https://raxxex.github.io/match-predictor/

## How it updates

- `.github/workflows/update.yml` runs every 6 hours, and on demand from **Actions → Update predictions → Run workflow**.
- `build.py` pulls the current season of each competition from football-data.org, refreshes international results, refits the models and writes `site/index.html`.
- The accuracy tests (`backtest.py`, plus the European test in `predict_europe.py`) re-run once a week.

## Setup (one time)

1. **Settings → Secrets and variables → Actions → New repository secret**: name `FD_KEY`, value = your football-data.org API key.
2. **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Coverage

Premier League, La Liga, Bundesliga, Serie A, Ligue 1, Brasileirão and the Champions League are all automatic, through the free football-data.org plan.
The Europa League is **not** on the free plan. Its results and fixtures live in `data/el_2026.csv`, kept current by a scheduled Claude task that follows `EL_UPDATE.md` (twice a week) and checks itself with `check_el.py`.

Probabilities aren't a guarantee, and bookmakers add a margin, so check value against real odds before betting.
