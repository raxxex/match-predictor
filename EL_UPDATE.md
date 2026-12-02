# Europa League data update (procedure for the scheduled task)

The free football-data.org plan has no Europa League, so its results and fixtures live in `data/el_2026.csv` and are updated by hand (or by the scheduled Claude task) using this procedure. Pushing a change to `main` makes GitHub Actions rebuild the site automatically.

## File format: `data/el_2026.csv`

```
md,date,home,hg,ag,away,time
5,2026-11-26,Viktoria Plzeň,4,0,Benfica,
6,2026-12-10,Milan,,,Sunderland,20:00
```

- `md`: league phase `1`–`8`; knockouts `PO` (knockout play-offs), `R16`, `QF`, `SF`, `F`. Each leg of a two-legged tie is its own row.
- `date`: `YYYY-MM-DD` (match date).
- `home` / `away`: **must be spelled exactly as in `data/el_countries.json`** (UEFA short names, e.g. `GNK Dinamo`, `Union SG`, `N.E.C. Nijmegen`, `Beşiktaş`). A team new to the competition must be added to `el_countries.json` with its country (English name, as in that file).
- `hg` / `ag`: goals. Use the score **after 90 minutes**. If only the after-extra-time score can be found, use that. Ignore penalty shoot-outs. Leave both empty for upcoming games.
- `time`: kick-off in **UTC** as `HH:MM`, only for upcoming games (empty once played). UEFA lists CET. From the last Sunday in October to the last Sunday in March, UTC = CET − 1h (21:00 → 20:00, 18:45 → 17:45). In summer time (April–May), UTC = CEST − 2h (21:00 → 19:00, 18:45 → 16:45).

## Steps

1. Find what happened since the last update. Compare the file with the official UEFA page "2026/27 Europa League: All the league phase fixtures and results" (search uefa.com). For knockouts, use UEFA's knockout fixtures and results pages.
2. For every played match whose row has no score: fill in `hg`/`ag` and clear `time`.
3. Add rows for every fixture in the **next 14 days** that is not in the file yet, with its UTC kick-off time.
4. **Verify before committing.** Never guess a score. Cross-check every new score with a second independent source: an ESPN match page or league table, BBC Sport, or the club's site. After the league-phase matchdays, run `python check_el.py`. Its table must match the published standings exactly (points for all 36 teams). If a score can't be confirmed, leave that row without a score and note it in the commit message.
5. Run `python check_el.py` and fix anything it reports until it prints `RESULT: OK`.
6. If the file changed, commit with message `Update Europa League data (<what changed>)` and push to `main`. If nothing changed, don't commit.
