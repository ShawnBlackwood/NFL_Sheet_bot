# Golf predictor

PGA Tour and DP World Tour stroke-play events from ESPN (no key).

* **Skill:** strokes per round against the field, adjusted for how hard each round played (fixed-effects fit; recent rounds count
  more; newcomers start a stroke below the field).
* **Tournament:** 20,000 simulations with the cut (top 65 and ties). Gives win / top 5 / top 10 / top 20 / make-cut chances with fair
  prices, and 72-hole matchups (a player who misses the cut loses; both missing = push).
* **Back-test** (84 events since Mar 2025): better than a flat guess on every market (top-20 Brier 0.129 vs 0.142, make cut 0.222 vs
  0.247). It is a little cautious on the very top players: its favourites won 10.7% of the time when it said 7.5%. Close matchups
  are coin flips, which is normal.
* **Setup:** repo variable `GOLF_SPREADSHEET_ID`; memory branch `golf-model-memory`. The PGA season restarts in January.
