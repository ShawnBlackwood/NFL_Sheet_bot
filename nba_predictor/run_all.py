"""Run the whole NBA prototype: collect -> compile -> back-test -> publish the workbook."""
import pickle

import collector
import compiler
import model
import publish
from config import PROCESSED

if __name__ == "__main__":
    collector.collect_games()
    collector.collect_injuries()
    collector.collect_polymarket()
    compiler.build()
    report, dists = model.backtest(model.load())
    report.to_csv(PROCESSED / "backtest.csv", index=False)
    pickle.dump(dists, open(PROCESSED / "dists.pkl", "wb"))
    publish.main()
