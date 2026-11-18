# NFL Matchup Predictor

A self-updating spreadsheet for NFL matchup research, player-prop lines (PrizePicks) and
prediction markets (Polymarket). It uses the last 3 completed seasons plus the current one.

Three bots run in sequence on GitHub Actions (`.github/workflows/nfl_predictor.yml`): twice
a day, and again on game days right after inactives are announced.

| Bot | File | Job |
|---|---|---|
| 1. Collector | `bot_collector.py` | Downloads from [nflverse](https://github.com/nflverse/nflverse-data): schedules with Vegas spreads, totals and moneylines, weather, roof and rest; weekly player and team stats; snap counts; injury reports; and player IDs. Also pulls live NFL market prices from Polymarket's public API. Downloads run in parallel. Completed seasons are cached and refreshed weekly; the current season is refreshed every run. |
| 2. Compiler | `bot_compiler.py` | Builds point-in-time tables: Elo ratings, recency-weighted team and player form, defense vs position, snap share, usage left behind by injured teammates, starting-QB changes, PrizePicks fantasy scoring and combo stats. Every rolling feature uses only games played before that row. |
| 3. Predictor | `bot_predictor.py`, `markets.py` | Trains the game and player models, measures them on games they never saw, predicts the upcoming week, and compares the probabilities with Polymarket prices. |
| 4. Learner | `bot_learner.py` | Stores every prediction, grades it after the game, corrects drifting stats, picks the best model settings each week, and adjusts bet thresholds from the real track record. |
| Publisher | `publisher.py` | Writes the Google Sheet (and an Excel copy), and keeps graded logs. |

## The spreadsheet

| Tab | What it shows |
|---|---|
| Overview | How to use it, break-even rates, data freshness, your Prop Checker record |
| Game Predictions | Pick, fair win %, Vegas no-vig %, Polymarket price, fair / Vegas / stats-only spread and total, form, weather, head-to-head, injuries |
| Polymarket Edges | Markets where the fair probability beats the price to buy (edge before fees) |
| Player Projections | Projected average for every PrizePicks stat, fantasy floor and ceiling, anytime-TD %, snap %, usage, vacated teammate usage, matchup |
| Prop Checker | **Your workspace.** Enter Player, Stat and Line; formulas return Over %, Under %, the fair line, and whether the pick beats PrizePicks break-even. The bot never overwrites it. |
| Prop Log | Every line you entered, graded automatically after the game |
| Team Power, Defense vs Position, Injuries | Matchup context |
| Model Accuracy | Held-out accuracy and calibration vs Vegas and a coin flip |
| Stat Models | Outcome-distribution settings per stat (used by Prop Checker) and the break-even inputs |
| Prediction Log | Every game prediction, graded automatically |

## How the bots learn over time

Each run goes collect → compile → **learn** → predict → **record** → publish.

1. **Memory.** Every game prediction, every player-stat distribution and every Polymarket price
   the model saw is stored (the last version made before kickoff). GitHub Actions keeps this memory on the
   `nfl-model-memory` branch so it survives between runs.
2. **Grading.** Once a game is final, each prediction is checked against what happened. Props
   are scored by where the actual result fell inside the predicted distribution; a
   well-calibrated model puts 80% of results inside its 80% range. A player who did not play is
   voided, the same way sportsbooks void a bet.
3. **Calibration (every run).** For each position group and stat, the last 6 weeks of graded
   props show whether predictions run high, low, too tight or too wide. The learned
   correction is weighted by evidence (n / (n + 150)), so a handful of games barely moves it.
   It flows into the Stat Models tab, so Prop Checker uses the corrected numbers automatically.
4. **Champion/challenger (weekly).** Five model settings, varying tree depth, learning rate,
   regularization and how much recent seasons count, are trained on earlier seasons and scored on
   the current one. A challenger replaces the champion only if it is at least 1% better.
5. **Decisions.** Best Bets need an edge above a learned threshold and are sized with quarter
   Kelly, capped at 2% of bankroll per bet and 10% in total. Weekly, once 30 or more Best Bets are graded:
   losing money or negative closing-line value (the price moving away from the model) raises the
   threshold; winning with positive closing-line value lowers it. The PrizePicks safety margin
   grows if your Prop Log hit rate falls short of what the model predicted.
6. **Bootstrapping.** On its first run, the learner replays the current season week by week
   (each week predicted only from earlier games), so it starts with weeks of real graded history.

The **Learning** tab shows all of it: scoreboard by week, calibration by stat, active
corrections, champion models, thresholds, and a change log. Run the workflow with
"Force retuning" checked to retune immediately.

## How the probabilities are built

**Games.** A stats-only model (ridge regression or gradient boosting, chosen by
leave-one-season-out cross-validation) is blended with the Vegas line. The weight is learned
from about 1,000 games and capped so the blend never goes past the line. Win, spread, total
and team-total probabilities come from the real historical spread of outcomes around the
estimate, which keeps NFL key numbers (3, 7). Result: the blend matches Vegas (win-probability
Brier 0.2095 vs 0.2100). On its own, the stats model is worse than the line, so it only gets
about 7% weight on margins and none on totals.

**Props.** A gradient-boosted projection for each stat and position group, plus a fitted
outcome distribution: a normal curve for QB passing, a skewed (square-root normal) curve for
yardage and receptions, and Poisson for touchdowns. Each distribution is chosen and fitted on
2025 games, then scored on 2026 games, so the accuracy numbers are out of sample. Against lines
set at each player's recent average, picks rated 58% or higher hit 58–69% depending on the stat.

**Caveats.** Real PrizePicks lines are sharper than those back-test lines, so expect lower hit
rates; the Prop Log measures the real number. Polymarket player-prop markets are thin (often
under $300 of liquidity), so treat those edges as leads to check, not trades. Edges are before
Polymarket fees. Bet only what you can afford to lose, and follow your state's laws.

## Setup

1. Share the Google Sheet as **Editor** with the `client_email` in the service-account JSON
   that the scholarship bot already uses.
2. In GitHub → *Settings → Secrets and variables → Actions*, add **`NFL_SPREADSHEET_ID`** (the
   ID in the sheet's URL). `GOOGLE_CREDS_JSON` already exists and is reused.
3. Merge this branch into the default branch; GitHub only runs schedules from there.
   *Actions → NFL Matchup Predictor → Run workflow* starts a run immediately.

### Run locally
```bash
cd nfl_predictor
pip install -r requirements.txt
python run_all.py            # writes data/output/NFL_Matchup_Predictor.xlsx
```
Set `NFL_SPREADSHEET_ID` and `GOOGLE_CREDS_JSON` to push to Google Sheets as well.
`NFL_CURRENT_SEASON`, `NFL_HISTORY_YEARS` and `POLYMARKET_MIN_LIQUIDITY` are optional overrides.
