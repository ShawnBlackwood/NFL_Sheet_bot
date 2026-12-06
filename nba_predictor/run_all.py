"""Run the whole NBA bot: collect -> compile -> back-test (4 learners + Monte Carlo) -> publish the workbook.

The back-test takes several minutes, so with NBA_REUSE_BACKTEST=1 a result saved in the memory folder less than
30 hours ago is reused (the workflow does the full back-test once a day and refreshes lines the rest of the time).
"""
import os
import pickle
import shutil
import time
import warnings

import pandas as pd

import collector
import compiler
import model
import odds
import publish
import sim
from config import MEMORY, PROCESSED

FILES = ("backtest.csv", "mc_backtest.csv", "dists.pkl")
SAVED = MEMORY / "backtest"
REQUIRED = ("method", "mae_xgb", "opp_history_gain_pct", "teammate_gain_pct", "matchup_gain_pct")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    collector.collect_games()
    collector.collect_injuries()
    collector.collect_polymarket()
    if odds.configured():
        try:  # PrizePicks / Underdog lines (The Odds API), paced to the shared monthly credits
            odds.fetch()
        except Exception as ex:  # noqa: BLE001
            print(f"Odds: skipped ({ex})")
    compiler.build()
    fresh = (SAVED / "dists.pkl").exists() and time.time() - (SAVED / "dists.pkl").stat().st_mtime < 30 * 3600
    if fresh:  # a back-test saved by an older version of the model (different columns or missing pieces) is not reusable
        fresh = set(pd.read_csv(SAVED / "backtest.csv").columns) >= set(REQUIRED) and {"_cal", "_matchup"} <= set(pickle.load(open(SAVED / "dists.pkl", "rb")))
    if os.environ.get("NBA_REUSE_BACKTEST") == "1" and fresh:
        for f in FILES:
            shutil.copy(SAVED / f, PROCESSED / f)
        print("Back-test: reusing the one saved in memory")
    else:
        report, dists = model.backtest(model.load())
        report.to_csv(PROCESSED / "backtest.csv", index=False)
        sim.backtest(model.trainable(model.load()), report, dists).to_csv(PROCESSED / "mc_backtest.csv", index=False)
        pickle.dump(dists, open(PROCESSED / "dists.pkl", "wb"))
        SAVED.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy(PROCESSED / f, SAVED / f)
    publish.main()
