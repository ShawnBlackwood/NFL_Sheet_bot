# NHL bot

Third sport on the shared `core/` engine (see `nfl_predictor/`, `nba_predictor/`).

- `collector.py`  league API (api-web.nhle.com): every regular-season box score for 3 seasons, upcoming schedule, Polymarket NHL snapshot
- `compiler.py`   point-in-time form, rest and back-to-back features for players and teams
- `model.py`      per-stat projections: best of gradient boosting, random forest, XGBoost, or their average (chosen on the earlier season), fallback to a recent average
- `sim.py`        Monte Carlo for Points (goals + assists) with real stat correlations
- `games.py`      team model: expected goals per side (Poisson) -> win chance, totals; `markets.py` prices Polymarket moneylines and totals
- `live.py`       learner (log, grade, accuracy), Picker (shared `core.slips`), Google Sheet writer
- `run_all.py`    collect -> compile -> back-test; then `python live.py`

No injury feed exists, so lineups are the players who played recently and goalies are the team's last starter.
Polymarket lists no NHL player props, so slips are built from lines pasted into the Lines Inbox tab.
