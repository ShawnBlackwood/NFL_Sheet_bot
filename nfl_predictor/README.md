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
| 5. Picker | `bot_picker.py` | Its own workflow (`nfl_picker.yml`). Scores your Lines Inbox (or the bot's Suggested Picks), builds Power/Flex slips with a Green/Yellow/Red risk grade, plays them in simulated PrizePicks, Underdog Fantasy and Polymarket accounts, and settles them from final stats. |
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

## Sheet layout

`sheet_style.py` restyles every tab on each run: tab colours by area (green = Picker, blue = picks and markets, orange = games and players, grey = models and logs), a dark frozen header with hover notes on the less obvious columns, columns sized to their content, `%` / `¢` / `$` number formats, alternating row shading, and colour cues (HIT/MISS, OVER/UNDER, injury status, risk grades, green colour scales on lean, edge and win %). Prop Checker and Lines Inbox only get the look; what you type there is never touched.

## Gameday email

`bot_mailer.py` (workflow `nfl_gameday_email.yml`, every evening at 7:17 pm Central) emails the bots' best plays for tomorrow's games to everyone the NFL Spreadsheet is shared with: Picker slips with stakes and expected payouts, top Suggested Picks, Polymarket Best Bets and game picks. Recipients are read from the sheet's sharing list each time (service accounts left out) and Bcc'd. It is sent from the bot's own Gmail with an app password: add the secrets `MAIL_USERNAME` and `MAIL_APP_PASSWORD`. Optional variables: `MAIL_EXCLUDE` (addresses to leave out) and `MAIL_TO` (used only if the sharing list can't be read). Each gameday is emailed once. Run it by hand from the Actions tab with *dry run* to preview without sending.

## Picker bot

- **Lines Inbox:** paste PrizePicks lines (Player, Stat, Line). An empty inbox falls back to Suggested Picks.
- **Slips:** 2-6 legs, one per team, Power and Flex, positive expected value only. Green slips are built
  first, then Yellow, then Red (at most 6 per slate; a leg is used in at most 2 slips).
- **Risk grade** by the chance a slip returns more than its stake: Green 45%+, Yellow 25-45%, Red under 25%.
- **Underdog Fantasy** plays the same slip as Standard (all must hit) or Insured (partial payout) using Underdog's standard multipliers (`UD_STANDARD` / `UD_INSURED` in `config.py`; check them against the app, as Underdog adjusts some picks' payouts). It is only played when those payouts make the slip profitable on average.
- **Picker Slips** is a Google Sheets table: Risk is a dropdown column and each row is shaded Green / Yellow / Red.
- **Simulated accounts** start at `PICKER_BANKROLL` (repository variable, $50-$100, default $100).
  Stakes: Green 5%, Yellow 3%, Red 1.5% of the balance, with at most 25% open at once. Slips are placed
  within 4 hours of the first kickoff. PrizePicks: one entry at standard payouts (`PP_POWER`, `PP_FLEX`
  in `config.py`; a player who does not play is removed and the slip pays at the smaller size). Polymarket:
  no parlays, so the stake is split across each leg's contract at the nearest listed line, at the ask.
- **Picker Account** tracks balance, ROI, total and biggest losses, the largest drop from a peak, and results by risk level.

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

The bot writes to Google Sheets as the service account
`nfl-sheets-bot@nfl-predictor-515117.iam.gserviceaccount.com`. It signs in **without a key**,
using Workload Identity Federation: GitHub proves the run comes from this repository, and Google
lets it act as the service account for about an hour. Google blocks key creation by default on
new projects, and with this method there is no key to leak.

1. **Share the Google Sheet** with the service account as Editor (already done).
2. **One-time Google Cloud setup.** Open [Cloud Shell](https://shell.cloud.google.com) while signed
   in as the project owner and run:
   ```bash
   PROJECT=nfl-predictor-515117
   REPO=ShawnBlackwood/Autonomous-Scholarship-Finder
   SA=nfl-sheets-bot@$PROJECT.iam.gserviceaccount.com
   gcloud config set project $PROJECT
   gcloud services enable sheets.googleapis.com iamcredentials.googleapis.com sts.googleapis.com
   gcloud iam workload-identity-pools create github --location=global --display-name="GitHub Actions"
   gcloud iam workload-identity-pools providers create-oidc nfl-repo --location=global \
     --workload-identity-pool=github --display-name="NFL predictor repo" \
     --issuer-uri="https://token.actions.githubusercontent.com" \
     --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
     --attribute-condition="assertion.repository=='$REPO'"
   NUM=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
   gcloud iam service-accounts add-iam-policy-binding $SA --role=roles/iam.workloadIdentityUser \
     --member="principalSet://iam.googleapis.com/projects/$NUM/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
   echo "projects/$NUM/locations/global/workloadIdentityPools/github/providers/nfl-repo"
   ```
   Only workflow runs from this repository can sign in as the service account.
3. **In GitHub**, go to *Settings → Secrets and variables → Actions*:
   - on the **Variables** tab, add `GCP_WORKLOAD_IDENTITY_PROVIDER` = the line the last command printed
   - on the **Secrets** tab, add `NFL_SPREADSHEET_ID` = the ID in the sheet's URL
4. Merge into the default branch; GitHub only runs schedules from there. *Actions → NFL Matchup
   Predictor → Run workflow* starts a run immediately. If the sheet can't be updated, the run's
   **Summary** page says why and what to fix.

A `GOOGLE_CREDS_JSON` key secret still works as a fallback when the variable above is not set.

### Run locally
```bash
cd nfl_predictor
pip install -r requirements.txt
python run_all.py            # writes data/output/NFL_Matchup_Predictor.xlsx
```
To push to Google Sheets from your own computer, set `NFL_SPREADSHEET_ID` and sign in with
`gcloud auth application-default login --impersonate-service-account=<service account>`, or set `GOOGLE_CREDS_JSON`.
`NFL_CURRENT_SEASON`, `NFL_HISTORY_YEARS` and `POLYMARKET_MIN_LIQUIDITY` are optional overrides.
