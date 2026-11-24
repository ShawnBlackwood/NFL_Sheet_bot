"""Collect -> compile -> back-test for both leagues. The back-test takes seconds, so it runs every time."""
import warnings

import pandas as pd

import collector
import compiler
import model
from config import LEAGUES, PROCESSED

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    collector.collect_all()
    compiler.build()
    pd.concat([model.backtest(league) for league in LEAGUES]).to_csv(PROCESSED / "backtest.csv", index=False)
