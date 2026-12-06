# To-do: task list for Claude Code (round 2)

Run with: `Work through TODO.md`. Tasks are ordered cheapest first. Do them top to bottom.

## Rules for every task (read once)
1. **Stay inside the task's scope.** Open only the files listed under "Files". Use `grep -n` to jump to a function and
   `sed -n 'A,Bp'` to read that range; never read a whole large file (tools/lineup/build.py is ~1,000 lines). Don't explore
   the repo, re-read this file between tasks, or summarise what you read.
2. **Check with the cheapest test that proves it.** `python3 -m py_compile <files>` always; a tiny inline test only where
   the task says. No full bot runs, no installs, no network calls unless the task says so. Memory-branch files are read
   with `git fetch -q origin <branch>` then `git show origin/<branch>:<path> | zcat`; never check those branches out.
3. **One commit per task**, message `<area>: <what changed>`, on the current branch. Don't push mid-list; push once at the
   end. Never force-push, never edit `main` or a `*-model-memory` branch, never open a pull request unless asked.
4. **Mark progress here** as you go: `[x]` done, `[!]` stopped at a breakpoint (add one line: why, and what is needed).
   Edit only the checkbox and that line.
5. **Breakpoints.** A `⛔ BREAKPOINT` line names a condition. If it is met, stop that task at once: don't try a
   workaround, don't ask the user, don't retry. Mark it `[!]`, commit whatever finished steps are safe, and go on to the
   next task. Items under "Needs the user" are skipped outright: mark nothing, move on.
6. **Gate on main.** Tasks tagged **(after merge)** need PR #77 on main. Check once at the start:
   `git fetch -q origin main && git merge-base --is-ancestor 1064b4c origin/main && echo merged`. If it doesn't print
   `merged`, mark every (after merge) task `[!]` "PR #77 not merged" without opening its files.
7. **End of list:** push, then print one short table: task, status, commit, and any `[!]` reasons. Nothing else.

---

## A. Small code tasks (no data needed)

### A1. [x] Unit tests for the new pure functions
- **Why:** the app-line code and the name matching have no tests; a cheap test file catches regressions for free later.
- **Files:** new `tests/test_core.py` only. Read just the signatures/docstrings of: `core/oddsapi.py` `budget`,
  `name_key`, `no_vig_over`, `american_prob`; `nba_predictor/odds.py` `weak_stats`; `tools/lineup/build.py` `mentions`.
- **Steps:**
  1. Plain `assert` tests runnable with `python3 -m pytest -q tests` (or `python3 tests/test_core.py` if pytest is
     missing; add a `__main__` block that runs every `test_*`). Set `sys.path` inside the file for `nba_predictor`
     and `tools/lineup`.
  2. Cover: `budget(None, …)` is huge; `budget(25, …)` is 0; `budget(381, 0.4, Dec 6)` ≈ 5; `no_vig_over(-110, -110)` = 0.5;
     `name_key("Shai Gilgeous-Alexander")` keeps the last name; `weak_stats` with empty log → `{"ast"}`, with 45 graded
     assists at 66% right → `set()`; `mentions("Will FC Köln win?", "1. FC Köln")` True, `mentions("Leeds Utd vs
     Arsenal", "Manchester United")` False.
  3. Run it once.
- ⛔ BREAKPOINT: if importing `build.py` or `nba_predictor/odds.py` needs packages that aren't installed, skip those
  tests (`pytest.importorskip` or a try/except) rather than installing anything. If a test fails because the code is
  wrong (not the test), stop: mark `[!]` with the failing assert; don't fix the code.

### A2. [x] NFL: keep weak stats out of app slips (same as NBA)
- **Why:** the NBA bot already drops stats that are below the 6-pick Flex break-even on graded app lines; NFL slips don't.
- **Files:** `nfl_predictor/odds.py` `board()` (~138); copy the pattern from `nba_predictor/odds.py` `weak_stats()`
  (grep it, read only that function).
- **Steps:**
  1. Add `weak_stats(bl=None)` with `WEAK_START = set()` (no NFL stat is known weak yet) and `MIN_GRADED = 30` (fewer
     NFL games). Stat names in the NFL log are the display names ("Receiving Yards"), so no `STATS` lookup.
  2. Filter in `board()` and print the left-out stats, as the NBA one does.
  3. Inline test with a fake log, as in A1.
- ⛔ BREAKPOINT: none expected; stop only if `py_compile` or the inline test fails after one fix.

### A3. [x] College totals: check, then calibrate like spreads
- [x] no change needed: n=535 graded totals, bot's side won 60.7%, claimed 60.2% on average.
- **Why:** spread chances now get a per-league calibration ("<league> · sides"); totals use the raw chance.
- **Files:** `cbb_predictor/live.py` `learn_winners` (~392) and the spread-apply block in `main()` (~483).
- **Steps:**
  1. Check first: from `cbb-model-memory:market_sides.csv.gz`, graded rows with `kind == "total"`: count, how often the
     bot's side won, and the average claimed chance (`max(p_bot0, 1-p_bot0)`).
  2. Only if the claimed chance is 5+ points above the hit rate on n ≥ 100: add a `"<league> · totals"` group and apply
     it to `_type == "totals"` rows, copying the spread lines exactly.
  3. Either way, record the three numbers on the task line.
- ⛔ BREAKPOINT: n < 100, or the gap is under 5 points → mark `[x]` "no change needed" with the numbers, no code edit.

---

## B. Checks after the merge (read memory branches, no code unless stated)

### B1. [!] (after merge) NBA: did app lines arrive?
- [!] PR #77 not merged (main at a6b8976).
- **Check:** `nba-model-memory:book_prop_log.csv.gz` exists; report rows, distinct dates, books, and graded count.
- ⛔ BREAKPOINT: the file is missing → mark `[!]` "no app lines logged: ODDS_API_KEY not set, or no NBA run since the
  merge" and stop. Don't touch workflow files.

### B2. [!] (after merge) NFL: did app lines arrive?
- [!] PR #77 not merged (main at a6b8976).
- **Check:** `nfl-model-memory:odds_props.json.gz` and `book_prop_log.csv.gz`: report `fetched_at`, `credits_left`,
  `markets`, events count, logged rows.
- ⛔ BREAKPOINT: missing → mark `[!]` "Picker hasn't run with the key yet" and stop.

### B3. [!] (after merge) Credit pace check
- [!] PR #77 not merged (main at a6b8976).
- **Check:** from B1/B2 and `nhl-model-memory` (its snapshot isn't on the branch; skip NHL if absent), list each bot's
  last `credits_left`. Flag if any is under 60 before the 25th of the month.
- ⛔ BREAKPOINT: always stops after reporting. No code changes; the shares are the user's call.

### B4. [!] NHL favourite −1.5: back on?
- [!] n=1, waiting: 21 graded games with expected goals; 1 favourite −1.5 lean (0 hit, 50.4% claimed). All −1.5 leans: 38.1% right vs 67.1% claimed.
- **Files:** `nhl_predictor/live.py` line ~320 (the "Favourite -1.5" row): read only the ~20 lines above it to see how
  `p_cover` / `covered` are built, then compute the same from `nhl-model-memory:game_log.csv.gz`.
- **Check:** graded count, hit %, average claimed chance.
- ⛔ BREAKPOINT: n < 50 → mark `[!]` "n=<n>, waiting". With n ≥ 50 and hit rate within 5 points of the claimed chance,
  remove the `if r.sport == "NHL":` block in `tools/lineup/build.py` `poly_sides`; otherwise leave it and note numbers.

### B5. [!] (after merge) NBA assists back in app slips?
- [!] PR #77 not merged (main at a6b8976).
- **Check:** in `nba-model-memory:book_prop_log.csv.gz`, graded `ast` rows and how often the lean was right.
- ⛔ BREAKPOINT: always stops after the check (`weak_stats()` restores assists itself). `[x]` only once n ≥ 40.

---

## C. Bigger builds (most credits; do last)

### C1. [!] (after merge) Daily Lineup: NFL props from real app lines
- [!] PR #77 not merged (main at a6b8976).
- **Files:** `tools/lineup/build.py`: `memory()` (~80), `nfl_props()` (~805); `core/oddsapi.py` `long_lines` docstring.
- **Steps:** where `nfl-model-memory:odds_props.json.gz` has an app line for a player/stat, use it instead of the
  Polymarket line and label it with the app name. Keep Polymarket where there is no app line.
- ⛔ BREAKPOINT: B2 was `[!]` → stop: mark `[!]` "waiting on B2".
- ⛔ BREAKPOINT: the NBA half needs the NBA bot to save its snapshot to `nba-model-memory` (it lives in the Actions
  cache). Don't change that here; it's listed under "Needs the user".

### C2. [!] NBA defender matchups (stats.nba.com), back-tested
- [!] run on request.
- ⛔ BREAKPOINT: needs network access to stats.nba.com (often blocks cloud IPs) and a multi-season back-test. Run only
  when the user asks for it by name. Otherwise mark `[!]` "run on request" and stop.

---

## Needs the user (skip; nothing for Claude to do)
- **Merge PR #77** (https://github.com/ShawnBlackwood/NFL_Sheet_bot/pull/77). Main is still at a6b8976; every
  "(after merge)" task waits on it. New commits on the branch join the PR by themselves.
- **`ODDS_API_KEY` secret** in the repository's Actions secrets.
- **Odds API plan.** Free plan: 500 credits/month shared by NBA (40%), NFL (30%) and NHL (30%) of the daily pace.
- **NBA snapshot on the memory branch** (OK to save `odds_props.json.gz`, ~50–200 KB a day, to `nba-model-memory`) so
  the Daily Lineup can use NBA app lines.
- **Second Daily Lineup refresh (~8 AM Central):** a scheduled task in claude.ai, not repository code.
- **NFL stays app-props only** on the apps; Polymarket NFL betting stays paused.

## Done
- Round 2 review (Dec 6): removed the `"manchester united": {"utd"}` alias; it made Manchester United match Leeds Utd and
  Sheffield Utd markets.
- Round 1 (Dec 6): soccer name aliases (2dfe1ef); NBA upsets look one slate ahead, tagged Tomorrow (1354bc1); college
  spread chances calibrated per league, untested on real data (93d940f); NHL Odds API pacing; old dashboard files
  deleted; Chalkboard dropped.
- Dec 5: college spread sign fix, NHL favourite −1.5 pause, NBA weak-stat filter on app slips.
