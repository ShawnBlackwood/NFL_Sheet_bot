"""NFL sheet styling: the shared engine (core/styling.py) plus the NFL tab colours and frozen columns."""
from core.styling import *  # noqa: F401,F403
from core.styling import configure, rgb

configure(
    tab_colors={
        **{t: rgb(0.16, 0.45, 0.82) for t in ("Suggested Picks", "Picks Record", "Polymarket Edges", "Prop Checker", "Prop Log")},
        **{t: rgb(0.93, 0.55, 0.13) for t in ("Game Predictions", "Player Projections", "Team Power",
                                              "Defense vs Position", "Injuries")},
        **{t: rgb(0.45, 0.47, 0.52) for t in ("Learning", "Model Accuracy", "Stat Models", "Prediction Log")},
    },
    frozen_cols={"Player Projections": 1, "Game Predictions": 4, "Suggested Picks": 1, "Picks Record": 2,
                 "Polymarket Edges": 1, "Injuries": 3, "Team Power": 1, "Defense vs Position": 1})
