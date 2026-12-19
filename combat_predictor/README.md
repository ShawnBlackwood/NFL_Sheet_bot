# Combat predictor (MMA)

UFC and PFL cards from ESPN (no key), every fight since 2016.

* **Winner:** fighter Elo (K 64, bigger for the first three fights; small red-corner edge).
* **Goes the distance:** logistic model on weight class, both fighters' finish rates, the Elo gap and five-round fights.
* **Total rounds:** distance chance plus the spread of finish times. Method splits (A by decision / inside the distance) treat
  winner and method as independent. ESPN does not say KO or submission, so those markets are not priced.
* **Back-test** (2,126 fights since 2024): winner 59.2% (65%+ calls: 71.7%), distance 60.3%, total rounds 64.7%.
* **Setup:** repo variable `COMBAT_SPREADSHEET_ID`; memory branch `combat-model-memory`. Boxing is not included (no free results
  feed with enough history).
