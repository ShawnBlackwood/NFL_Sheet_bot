"""Run the whole NHL bot: collect -> compile -> back-test (player model, Monte Carlo, team model).

The back-test takes a few minutes, so with NHL_REUSE_BACKTEST=1 a result saved in the memory folder less than 30 hours
ago is reused (the workflow does the full back-test once a day and refreshes lines the rest of the time)."""
import os
import pickle
import shutil
import time
import warnings

import pandas as pd

import collector
import compiler
import games
import model
import odds
import sim
from config import MEMORY, PROCESSED

FILES = ("backtest.csv", "mc_backtest.csv", "team_backtest.csv", "dists.pkl")
SAVED = MEMORY / "backtest"
REQUIRED = ("method", "mae_xgb", "mae_recent_average", "matchup_gain_pct")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    collector.collect_games()
    collector.collect_polymarket()
    collector.collect_injuries()
    compiler.build()
    if odds.configured():
        odds.fetch()
    fresh = (SAVED / "dists.pkl").exists() and time.time() - (SAVED / "dists.pkl").stat().st_mtime < 30 * 3600
    if fresh:
        fresh = set(pd.read_csv(SAVED / "backtest.csv").columns) >= set(REQUIRED) and (SAVED / "team_backtest.csv").exists()
    if os.environ.get("NHL_REUSE_BACKTEST") == "1" and fresh:
        for f in FILES:
            shutil.copy(SAVED / f, PROCESSED / f)
        print("Back-test: reusing the one saved in memory")
    else:
        p = model.load()
        report, dists = model.backtest(p)
        report.to_csv(PROCESSED / "backtest.csv", index=False)
        sim.backtest(p, dists).to_csv(PROCESSED / "mc_backtest.csv", index=False)
        games.backtest().to_csv(PROCESSED / "team_backtest.csv", index=False)
        pickle.dump(dists, open(PROCESSED / "dists.pkl", "wb"))
        SAVED.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy(PROCESSED / f, SAVED / f)
