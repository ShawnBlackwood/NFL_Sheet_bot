# To-do: task list for Claude Code (round 3)

Run with: `Work through TODO.md`. Tasks are ordered cheapest first. Do them top to bottom.

## Rules for every task (read once)
1. **Stay inside the task's scope.** Open only the files listed under "Files". Use `grep -n` to jump to a function and
   `sed -n 'A,Bp'` to read that range; never read a whole large file (tools/lineup/build.py is ~1,100 lines). Don't explore
   the repo, re-read this file between tasks, or summarise what you read.
2. **Check with the cheapest test that proves it.** `python3 -m py_compile <files>` and `python3 -m pytest -q tests`
   always; a tiny inline test only where the task says. No full bot runs, no installs, no network calls unless the task
   says so. Memory-branch files are read with `git fetch -q origin <branch>` then `git show origin/<branch>:<path> | zcat`;
   never check those branches out.
3. **Imports:** any module in a bot folder (`nba_predictor/`, `nfl_predictor/`, `nhl_predictor/`, `cbb_predictor/`) must
   import `config` before anything from `core` (config puts the repo root on the path). The test
   `test_bot_entry_points_import_like_the_workflows` checks this; run it after touching a bot module.
4. **One commit per task**, message `<area>: <what changed>`, on the current branch. Don't push mid-list; push once at the
   end. Never force-push, never edit `main` or a `*-model-memory` branch, never open a pull request unless asked.
5. **Mark progress here** as you go: `[x]` done, `[!]` stopped at a breakpoint (add one line: why, and what is needed).
   Edit only the checkbox and that line.
6. **Breakpoints.** A `⛔ BREAKPOINT` line names a condition. If it is met, stop that task at once: don't try a
   workaround, don't ask the user, don't retry. Mark it `[!]`, commit whatever finished steps are safe, and go on to the
   next task. Items under "Needs the user" are skipped outright: mark nothing, move on.
7. **Date-gated tasks** say "not before <date>". If today is earlier, mark `[!]` "not due until <date>" without opening
   any file.
8. **End of list:** push, then print one short table: task, status, commit, and any `[!]` reasons. Nothing else.

---

## A. Small code tasks (no data needed)

### A1. [x] Unit test for the Daily Lineup's app-line props
- **Why:** `app_props()` (new in #79) merges apps posting the same line and lists other apps' lines as alternatives;
  nothing tests it.
- **Files:** `tests/test_core.py` (append only); read `tools/lineup/build.py` `app_props()` (grep it) and nothing else.
- **Steps:**
  1. Build a tiny App Lines frame in the test (columns: `_tip` an hour from now, `_gid` "2026_14_DET_ATL", `_stat`,
     `Player`, `Stat`, `App`, `Line`, `Projection`, `Lean`, `Chance %`, `Verdict`) with one player on three apps: two
     at the same line, one a point lower. Monkeypatch `build.memory` to return it for `nfl-model-memory` and an empty
     frame otherwise. One NFL game row in `d` (`sport`, `id`, `aab`="DET", `hab`="ATL", `ct` a Central timestamp).
  2. Assert: one pick; its text names both same-line apps; one alternative; a `Pass` verdict row is ignored; a row
     whose projection is on the other side of the line is dropped.
- ⛔ BREAKPOINT: if the test fails because the code is wrong (not the test), stop: mark `[!]` with the failing assert;
  don't fix the code.

---

## B. Checks (read memory branches only, no code)

### B1. [!] NBA: app lines saved for the lineup?
- [!] no NBA run has saved app lines yet (last memory update 05:09 UTC, before #79; odds_props: 5 games, player_points, 376 credits left). The post-merge rerun hadn't finished.
- **Check:** on `nba-model-memory`: `app_lines.csv.gz` (rows, games, apps, Strong/Playable count), `odds_props.json.gz`
  (`fetched_at`, `credits_left`, `markets`) and `book_prop_log.csv.gz` (rows, graded).
- ⛔ BREAKPOINT: `app_lines.csv.gz` missing → mark `[!]` "no NBA run has saved app lines yet" and stop.

### B2. [!] NFL: app lines saved for the lineup?
- [!] waiting for the next NFL Picker run (no app_lines.csv.gz yet; odds_props: 4 games, player_reception_yds, 372 left; book_prop_log 183 rows, 0 graded).
- **Check:** the same three files on `nfl-model-memory`.
- ⛔ BREAKPOINT: `app_lines.csv.gz` missing → mark `[!]` "waiting for the next NFL Picker run" and stop.

### B3. [!] Credit pace
- [!] reported: NBA 376, NFL 372 credits left (Dec 6 05:07 UTC). Both well above 60; no flag.
- **Check:** the latest `credits_left` from B1 and B2 (NHL's snapshot isn't on its branch; skip it). Flag if under 60
  before the 25th of the month.
- ⛔ BREAKPOINT: always stops after reporting. No code changes; the shares are the user's call.

### B4. [!] NFL app lines: first graded week (not before 2026-12-08)
- [!] not due until 2026-12-08.
- **Check:** `nfl-model-memory:book_prop_log.csv.gz` rows with result OVER/UNDER: count, how often the lean was right
  (`p_over` vs 0.5 against the result), by app and by stat.
- ⛔ BREAKPOINT: fewer than 30 graded → mark `[!]` "n=<n>, waiting".

### B5. [!] NBA assists back in app slips? (not before 2026-12-13)
- [!] not due until 2026-12-13.
- **Check:** graded `ast` rows in `nba-model-memory:book_prop_log.csv.gz` and how often the lean was right.
- ⛔ BREAKPOINT: always stops after the check (`weak_stats()` restores assists itself). `[x]` only once n ≥ 40.

### B6. [!] NHL favourite −1.5: back on? (not before 2026-12-20)
- [!] not due until 2026-12-20.
- **Files:** `nhl_predictor/live.py` ~320 (the "Favourite -1.5" row): read only the ~20 lines above it, then compute the
  same from `nhl-model-memory:game_log.csv.gz`.
- ⛔ BREAKPOINT: fewer than 50 graded favourite −1.5 leans → mark `[!]` "n=<n>, waiting". With 50+ and a hit rate
  within 5 points of the claimed chance, remove the `if r.sport == "NHL":` block in `tools/lineup/build.py`
  `poly_sides`; otherwise leave it and note the numbers.

---

## C. Browser check (Claude in Chrome only)

### C1. [!] Daily Lineup page shows app lines (not before the 4:45 AM CT build after B1 or B2 passed)
- [!] not due: B1 and B2 haven't passed, and the next build is 4:45 AM CT Dec 6.
- **Check:** open the Daily Lineup artifact (https://claude.ai/artifact/FDN9mGV8Gp6T2GtT9q4PGt), Player props tab.
  Report: how many picks name an app in brackets (e.g. "(PrizePicks, Underdog)"), and the build time at the top.
- ⛔ BREAKPOINT: the page won't open, or this isn't running in Chrome → mark `[!]` and stop. Don't edit the artifact.
- ⛔ BREAKPOINT: no app picks while B1 or B2 found Strong/Playable rows for today → mark `[!]` "lineup didn't pick up
  app lines; check app_props()" and stop. Don't debug it.

---

## D. On request only

### D1. [!] NBA defender matchups (stats.nba.com), back-tested: ON HOLD
- [!] on hold (user, Dec 6). Skip without opening anything.
- When resumed: stats.nba.com blocks cloud servers and GitHub Actions, so the download runs on the user's computer with
  `tools/nba_matchups/download.py` (then `--push` to nba-model-memory `matchups/`); the back-test runs after that.

---

## Needs the user (skip; nothing for Claude to do)
- **Odds API plan.** Free plan: 500 credits/month shared by NBA (40%), NFL (30%) and NHL (30%) of the daily pace, so
  each run gets 1 market for the soonest few games. A paid plan lifts that with no code change.
- **NFL stays app-props only** on the apps; Polymarket NFL betting stays paused.

## Done
- Dec 6: Daily Lineup 8 AM refresh set up (scheduled task, 8:12 AM CT daily; on NFL days it runs the Picker first if its app lines are 12h+ old).
- Dec 6: #79 (squash 7ea401b): NBA run crash fixed (core imported before config); Daily Lineup props from real app lines;
  ParlayPlay counted as an app; NBA app-line download saved to `nba-model-memory`.
- Dec 6: #77: app lines for NBA/NFL, paced credits (NHL too), college spread fix and calibration, Daily Lineup tabs,
  soccer aliases (utd removed), NBA upset look-ahead, NFL weak-stat filter, tests. College totals checked: no change
  needed (535 graded, 60.7% won vs 60.2% claimed).
- Dec 5–6: old dashboard data files deleted; Chalkboard dropped.
