# Baseball predictor

MLB plus the winter leagues (Dominican LIDOM, Venezuela LVBP, Mexico Pacific LMP, Puerto Rico LBPRC, Australia ABL), from the free
MLB Stats API (no key).

* **Model:** per-league team run model (attack, run prevention, home edge; weighted Poisson regression). The starting pitcher
  scales the opponent's runs (his runs per inning vs his team's usual starter, shrunk by 40 innings). Runs follow a negative
  binomial, and extra innings are resolved.
* **Markets:** moneyline, run line (±1.5), total runs, team totals, with fair prices and fair lines.
* **Back-test** (walk-forward weekly, Mar 2025 to Dec 2026, 6,709 games): moneyline 54.6% (MLB 54.9%), run line 60%,
  total 61%, team total 60%. Line-market rates are against the bot's own picked lines, not book lines.
* **Winter leagues:** rosters churn weekly, so team ratings are trusted less there (more shrinkage). Their moneylines barely beat
  "always take the home team"; totals and run lines hold up better. The feed lists winter starters only some days; otherwise the
  game is priced on team strength alone.
* **Setup:** share a Google Sheet with the service account and set the repo variable `BASEBALL_SPREADSHEET_ID`. The memory branch
  is `baseball-model-memory`. The first run downloads about 8,000 box scores (about 3 minutes).
