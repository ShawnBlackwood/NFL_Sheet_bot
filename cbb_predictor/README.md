# College basketball (CBB men's, WCBB women's)

Team-level only: winner, spread and total, for the full game and for each half (CBB) or quarter and half (WCBB). No player props.

- `collector.py`  ESPN scoreboards (all Division I games, with per-period scores) and Polymarket snapshots
- `compiler.py`   opponent-adjusted offence/defence ratings, form, rest, venue; point-in-time
- `model.py`      per-segment expected points (gradient boosting), margin/total errors, back-test, projections
- `markets.py`    Polymarket moneylines, spreads and totals priced against the model, anchored to the market
- `live.py`       tabs, prediction log and grading, closing line value, Google Sheet writer (`python run_all.py && python live.py`)
