# NFL Matchup Predictor

A self-updating spreadsheet that uses the last 3 NFL seasons plus the current one
to preview every upcoming matchup and predict both **team** and **player** performance.

Three bots run in sequence on a daily GitHub Actions schedule
(`.github/workflows/nfl_predictor.yml`):

| Bot | File | Job |
|---|---|---|
| 1. Collector | `bot_collector.py` | Downloads schedules (with Vegas spreads/totals, weather, roof, rest days), weekly player stats, weekly team stats and official injury reports from [nflverse](https://github.com/nflverse/nflverse-data). |
| 2. Compiler | `bot_compiler.py` | Cleans and joins the datasets into team-game, player-game and defense-vs-position tables. Computes Elo ratings and recency-weighted rolling form, using only games *before* each row. |
| 3. Predictor | `bot_predictor.py` | Trains the game and player models, checks them on this season's games they never saw, then predicts the upcoming week. |
| Publisher | `publisher.py` | Writes the tabs to an Excel file and (optionally) your Google Sheet, and keeps a graded log of every prediction. |

## What the spreadsheet contains

- **Game Predictions**: pick, win %, predicted score, model vs Vegas spread and total with the "edge," Elo, offensive/defensive EPA per play, rest, division game, roof, temperature, wind, 3-year head-to-head, and key players listed Out or Doubtful.
- **Player Projections**: for QB/RB/WR/TE, the projected PPR points with a floor–ceiling range (10th–90th percentile), anytime-TD %, passing, rushing and receiving lines, target and carry share, what the opponent allows to that position, team implied points, and the player's past average against this opponent.
- **Team Power**: Elo power ranking, record, points scored and allowed, and EPA efficiency ranks.
- **Defense vs Position**: recent PPR points allowed to each position, ranked (1 = toughest).
- **Injuries**: the latest official report for each team.
- **Model Accuracy**: error on held-out games compared with Vegas and a naive recent-form baseline.
- **Prediction Log**: every pick, graded automatically once the game is final.

### Factors the models use
Game model: Elo, recent points for/against, offensive and defensive EPA/play, yards, yards per
pass and per rush (for and against), turnovers, takeaways, sacks made and allowed, pass rate,
recent win rate, season win %, rest days, home/neutral site, division game, dome/outdoors,
temperature, wind, and the Vegas spread and total. The tool tries a ridge regression and a
gradient-boosted model and keeps whichever scores better on held-out games.

Player model: the player's recent stats and efficiency (EPA), usage (target, carry and air-yard
share), last-3-game average, experience, home/away, team implied points and spread (game
script), team pace and pass rate, the opponent's defensive EPA, pass and rush yards allowed,
and sacks, how that defense has done against the player's position, and weather and roof.

## Setup

1. **Create a blank Google Sheet** and copy its ID from the URL
   (`docs.google.com/spreadsheets/d/<THIS_PART>/edit`).
2. **Share the sheet** (Editor) with the `client_email` in the service-account JSON you
   already use for the scholarship bot.
3. In GitHub → *Settings → Secrets and variables → Actions*, add a secret
   **`NFL_SPREADSHEET_ID`**. `GOOGLE_CREDS_JSON` is already there and is reused.
4. *Actions → NFL Matchup Predictor → Run workflow* to run it immediately. After that it runs
   every morning. Each run also attaches the `.xlsx` file as a downloadable artifact.

### Run locally
```bash
cd nfl_predictor
pip install -r requirements.txt
python run_all.py            # writes data/output/NFL_Matchup_Predictor.xlsx
```
Set `NFL_SPREADSHEET_ID` and `GOOGLE_CREDS_JSON` to push to Google Sheets as well.
`NFL_CURRENT_SEASON` and `NFL_HISTORY_YEARS` override the season window.

## Accuracy
NFL games are close to a coin flip, and the betting market is hard to beat. On 2026's
held-out games (Weeks 1–10), the game model was about as accurate as the Vegas line:
66% of winners vs 68% for the Vegas favorite, and an average margin error of 9.8 points vs 9.6.
Player projections roughly match a recent-form average. The anytime-TD model clearly beats
the base rate. The **Prediction Log** keeps a running record, so you can see how the model is
doing over time. Treat a big "edge" as a reason to look closer, not as a lock.
