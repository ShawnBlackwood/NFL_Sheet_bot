# NBA prototype

A first NBA version of the NFL bots, built as a **sibling folder** so nothing here touches the running NFL
system. It is a manual-run prototype (no workflow, no learner, no Picker yet).

```bash
cd nba_predictor
pip install -r requirements.txt
python run_all.py       # collect -> compile -> back-test -> data/output/NBA_Prototype.xlsx (about a minute, cached after the first run)
```
(`collector.py`, `compiler.py`, `model.py` and `publish.py` can also be run separately.)

| File | Job |
|---|---|
| `collector.py` | ESPN schedule days -> parsed box scores for every finished game (minutes, points, rebounds, assists, threes, steals, blocks, turnovers, starter flag, DNP), DraftKings spread/total, the injury report, Polymarket prices |
| `compiler.py` | Rolling form (halflife 8 games), rest days, back-to-backs, games missed, team scoring form, opponent form, game lines; one row per player-game plus one per rotation player for each upcoming game |
| `model.py` | Per-stat gradient boosting; a stat uses the model only if it clearly beat a plain recent average on the earlier season; back-test; projections with 10th-90th percentile ranges |
| `distributions.py` | Projection -> P(over any line) (copied from the NFL bot; moves to a shared core later) |
| `props.py` | Projections vs live Polymarket player props (before fees) |
| `publish.py` | The five-tab workbook |

## Data sources
ESPN's public site API (scoreboard, summary box scores, injuries). The NBA's own stats and CDN sites are blocked
from this environment (403 / no connection), so they are not used. Polymarket NBA series id `10345`.

## First back-test (2026-27 games, 5,184 player-games, model trained on earlier seasons only)
Model vs a recent (exponentially weighted) average: **Pts+Rebs+Asts 4.2% lower average error**, Pts+Rebs 3.9%,
Pts+Asts 3.7%, Rebs+Asts 3.5%, Points 3.0%, Rebounds 2.7%, Turnovers 1.6%. Assists, threes, steals, blocks and
Blks+Stls fall back to the recent average (the model did not clearly beat it on the earlier season).
**Teammate absences** (recent production of a team's missing regulars) then lifted it to a **3.2% average gain**
(Pts+Rebs+Asts 6.5%, Points 5.4%, Assists 3.2%; significant on 11 of 12 stats), so the model now beats the recent
average on 9 of 12 stats. **Rest** (rest days, back-to-backs, games missed) added only 0.15% on average: once recent minutes are known, rest
adds almost nothing in the NBA.

## Next
1. Team model for spreads and totals; PrizePicks lines through a Lines Inbox tab.
2. Extract the shared core (learner, Picker, markets, publisher, styling) from `nfl_predictor/` so each sport is a
   small adapter, then add the learner, the Picker, a workflow and the Google Sheet publish.

## Other sports (data checks)
| Sport | Source | Polymarket |
|---|---|---|
| NHL | `api-web.nhle.com` (schedule, box scores with shots/hits/TOI, game logs) | series `10346`; **team markets only, no player props** |
| MLB | `statsapi.mlb.com` (schedule, game logs) | series `3` (offseason, not checked) |
| WNBA | ESPN, same API pattern as the NBA (`basketball/wnba`) | series `10105` (not checked) |

# live bots (learner + Picker) write to a Google Sheet when NBA_SPREADSHEET_ID is set
