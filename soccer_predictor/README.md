# Soccer Predictor

Spreads (goal lines) and team totals for the Premier League, La Liga, Serie A, Bundesliga, Ligue 1, Championship, Eredivisie,
Primeira Liga, Liga MX and MLS, one Google Sheet tab per league.

    python live.py     # collect (ESPN), predict the next 7 days, log and grade picks, write the sheet

- `collector.py`: every match from ESPN's public scoreboard; history kept in the `soccer-model-memory` branch.
- `model.py`: weighted Poisson attack/defence ratings per league, score grid, spread and team-total chances, picks, back-test.
- `live.py`: the sheet tabs (Overview, one per league, Prediction Accuracy, Results, Backtest).

Sheet: `SOCCER_SPREADSHEET_ID` (shared with the bots' service account). Workflow: `.github/workflows/soccer_predictor.yml`.
