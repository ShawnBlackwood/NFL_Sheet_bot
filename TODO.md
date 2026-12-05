# To-do

Bigger changes and decisions left for later (Dec 5, 2026). Easy fixes from the same review are already in.

## Needs you
- [ ] **Odds API plan.** The free plan (500 credits/month) is shared by the NHL, NBA and NFL bots, so each fetch only takes a
      few markets. A paid plan (about $30/month for 20K credits; check the current price) lets every market through. Nothing
      in the code changes: the pacing reads the credits left.
- [ ] **Old lineup assets.** The unused history and Bot Learning Progress files on the Daily Lineup artifact can be deleted
      once you OK it.
- [ ] **Chalkboard lines.** No feed found for Chalkboard yet; The Odds API covers PrizePicks, Underdog, Pick6 and Betr.

## Model work
- [ ] **NBA defender matchups.** Pull stats.nba.com box-score matchups (who guarded whom, points allowed per possession) and
      back-test before using it. Team-level matchup and player-vs-team history added almost nothing (+0.2% on points at best).
- [ ] **College over-confidence.** With the swapped-team spread rows removed, the bot's side won 59.4% (n=379) while it
      claimed 75.1% on average. Shrink college spread / moneyline chances toward the market until they line up.
- [ ] **NHL favourite -1.5.** Turned off on the Daily Lineup (6 of 16 won vs 66.6% claimed). Turn back on after about 50 are
      graded, if the hit rate is near the claimed chance.
- [ ] **NBA assists on app boards.** Left out of slips until 40+ graded app lines show the bot above 54.2%; it returns on
      its own. Points (58.0%) and rebounds (55.7%) stay.

## Daily Lineup
- [ ] Use the real app lines (App Lines tabs) for player props instead of Polymarket where both exist.
- [ ] Second refresh around 8 AM Central to pick up overnight line moves and injury news.
- [ ] Longer NBA upset look-ahead (today only covers the next slate).
- [ ] Soccer name aliases: Köln, AZ Alkmaar and similar names miss the Polymarket match.

## NFL
- [ ] Keep NFL to app props only. Polymarket NFL betting stays paused until the sides model shows an edge.
