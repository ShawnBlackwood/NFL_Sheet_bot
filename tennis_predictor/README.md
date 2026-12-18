# Tennis predictor

ATP and WTA tour-level singles, priced from ESPN's public tennis scoreboard (no API key).

## What it prices

| Market | How |
|---|---|
| Match winner | Surface Elo: each player has an overall rating and one each for hard, clay and grass, and a match blends the two. K shrinks as a player plays more. Players with few rated matches are pulled toward 50%. A best-of-5 match (men's Grand Slam main draw) stretches the same per-set edge. |
| Set spread (±1.5 sets) | Serve model: each player's chance of winning a point on serve is the tour/surface average plus or minus a gap, chosen so the point-by-point match chance equals the Elo chance. An exact game → set → match calculation (tiebreak at 6-6) gives every set score. |
| Total games | Same calculation, every games total. A learned tilt slides the curve: a tour-wide part (the plain serve model runs about a game long) plus each player's own part (big servers run long), shrunk toward zero. |
| Game spread | Same calculation, every games margin. |

The bot logs every match's pre-match prediction, grades it when the match is final (retirements and walkovers are void), and learns a
confidence scale per market (`core.calibrate`) from the graded record and the walk-forward back-test.

## Sheet tabs

Overview, Best Bets, ATP, WTA, Results, Prediction Accuracy, Learning, Backtest, Ratings.

The ATP and WTA tabs show the fair line (no margin) for every market. Compare it with the app's line yourself: there are no live tennis
prices in this bot yet.

## Back-test (walk-forward, since 2025-01-01, 11.7k matches)

* Match winner: 63.6% right (stronger calls are better: 80-90% confidence picks were right 80% of the time).
* Line markets, last 120 days: set spread 61%, total games 68%, game spread 60%, measured against the bot's own picked lines (not book lines).

## Setup

1. Make a Google Sheet and share it (Editor) with the service account the other bots use.
2. Set the repository variable `TENNIS_SPREADSHEET_ID` to the sheet's id.
3. The `Tennis Predictor` workflow runs every six hours. Its model memory (match history, prediction log, calibration) is kept on the
   `tennis-model-memory` branch. The first run backfills the history from 2024 (about 20 seconds).

Run locally with `python live.py` (writes CSVs to `data/output` when no sheet is configured).

## Limits

* ESPN lists tour-level events only (no Challengers or ITF), so newcomers have few rated matches.
* Surface comes from a list of tournament names. Anything not on the list counts as hard court.
