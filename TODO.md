# To-do: task list for Claude Code

Run with: `Work through TODO.md`. Tasks are ordered cheapest first. Do them top to bottom.

## Rules for every task (read once)
1. **Stay inside the task's scope.** Open only the files listed under "Files". Use `grep -n` to jump to a function and
   `sed -n 'A,Bp'` to read that range; never read a whole large file (tools/lineup/build.py is ~1,000 lines). Don't explore
   the repo, re-read this file between tasks, or summarise what you read.
2. **Check with the cheapest test that proves it.** `python3 -m py_compile <files>` always; a tiny inline test only where
   the task says. No full bot runs, no installs, no network calls unless the task says so.
3. **One commit per task**, message `<area>: <what changed>`, on the current branch. Don't push mid-list; push once at the
   end. Never force-push, never edit `main` directly, never open a pull request unless asked.
4. **Mark progress here** as you go: `[x]` done, `[!]` stopped at a breakpoint (add one line: why, and what is needed).
   Edit only the checkbox and that line.
5. **Breakpoints.** A `⛔ BREAKPOINT` line names a condition. If it is met, stop that task at once: don't try a
   workaround, don't ask the user, don't retry. Mark it `[!]`, commit whatever finished steps are safe, and go on to the
   next task. Tasks marked "Needs the user" are skipped outright: mark nothing, move on.
6. **End of list:** push, then print one short table: task, status, commit, and any `[!]` reasons. Nothing else.

---

## A. Small code tasks (no data needed)

### A1. [x] Soccer name aliases for Polymarket matching
- **Why:** 1. FC Köln and AZ Alkmaar games miss their Polymarket markets, so those games get no market price.
- **Files:** `tools/lineup/build.py`: `norm_txt` (~line 89), `tokens` (~98), `mentions` (~102), `soccer_sides` (~359).
- **Steps:**
  1. Add a small `ALIASES` dict near `norm_txt`, mapping normalised ESPN names to Polymarket's words: `"1. fc koln"` /
     `"fc koln"` → `"koln"`/`"cologne"`, `"az alkmaar"` → `"az"`, plus any obvious ones in the same style
     (`"psv eindhoven"` → `"psv"`, `"internazionale"` → `"inter"`). Keep it to about 10.
  2. Apply it inside `tokens()` so both the ESPN name and Polymarket's text go through it.
  3. Check inline: `mentions("Will FC Köln win?", "1. FC Köln")`, `mentions("AZ vs Ajax", "AZ Alkmaar")` → True, and
     `mentions("AZ vs Ajax", "Ajax")` stays True, `mentions("Ajax vs PSV", "AZ Alkmaar")` → False.
- ⛔ BREAKPOINT: if an alias makes two different teams in the same league match each other, drop that alias. If the
  inline check still fails after one fix, stop.

### A2. [x] NBA upset look-ahead: next two slates instead of one
- **Why:** upset alerts only look at the next slate, so a game the day after gets no early warning.
- **Files:** `tools/lineup/build.py`: `upsets()` (~865) and only the line in `build()` (~583) that calls it.
- **Steps:**
  1. Find the date filter that limits NBA games in `upsets()` to `day`; widen it to `day` and `day + 1` for NBA only.
  2. Tag rows from the extra day with a `"Tomorrow"` label, using whatever field the row already has for notes.
  3. `py_compile`.
- ⛔ BREAKPOINT: if `upsets()` gets its games from the slate already built for `day` (not its own date filter), widening
  it means fetching another ESPN slate. Stop: mark `[!]` "needs a second slate() call; check cost first".

---

## B. Data checks (read local logs only, no network)

### B1. [x] College over-confidence: shrink spread and moneyline chances
- **Why:** with the swapped-team spread rows dropped, the bot's side won 59.4% (n=379) while claiming 75.1% on average.
- **Files:** `cbb_predictor/live.py`: `log_sides` (~252) and the calibration block (~397–410); `core/calibrate.py` only
  for its `learn` / `apply` signatures.
- **Steps:**
  1. `grep -n` for how `calibrate.learn` gets its `groups`. If spread and moneyline sides are already a group, this task
     is done: calibration will catch up as games are graded. Mark `[x]` with that note.
  2. If not, add the sides log (fixed rows only, `first_logged >= 2026-12-06`) as its own calibration group, keyed
     `"<league> · sides"`, and apply it where the side chances are shown. Copy the pattern already used at ~480.
  3. `py_compile`.
- ⛔ BREAKPOINT: the sides log file lives on the bot's memory branch. If it is not in this checkout, do steps 1–3
  without testing against real rows, and say "untested on real data" in the commit.

---

## C. Wait for graded data (check, then usually stop)

Each check is one `zcat | python` count. If the threshold isn't met, mark `[!]` "n=<count>, waiting" and move on.
Costs almost nothing to run every few days.

### C1. [!] NHL favourite −1.5 puck lines back on?
- [!] n=0, waiting: no graded Daily Lineup −1.5 history exists on any memory branch yet (the lineup doesn't log its picks).
- **Files:** `tools/lineup/build.py`, the `if r.sport == "NHL":` block in `poly_sides` (~480).
- **Check:** count graded NHL favourite −1.5 lean picks in the Daily Lineup history (on the memory branch).
- ⛔ BREAKPOINT: fewer than 50 graded → stop. With 50+: remove the block only if the hit rate is within 5 points of
  the average claimed chance; otherwise leave it and note the numbers.

### C2. [!] NBA assists back in app slips?
- [!] n=0, waiting: no book_prop_log.csv.gz on nba-model-memory yet (app lines start once PR #77 is merged).
- **Files:** none to edit. `nba_predictor/odds.py` `weak_stats()` already restores a stat automatically.
- **Check:** in `book_prop_log.csv.gz`, count graded `ast` rows and how often the lean was right.
- ⛔ BREAKPOINT: always stops after the check. Mark `[!]` with n and hit %. Mark `[x]` only once n ≥ 40.

---

## D. Bigger builds (most credits; do last)

### D1. [!] Daily Lineup: use real app lines for player props
- [!] NFL snapshot odds_props.json.gz not on nfl-model-memory yet (Picker hasn't run with ODDS_API_KEY / PR #77 not merged).
- **Why:** NBA and NFL props on the page are priced against Polymarket; the bots now pull the real PrizePicks /
  Underdog lines.
- **Files:** `tools/lineup/build.py`: `memory()` (~80), `props()` (~704), `nfl_props()` (~787); `core/oddsapi.py`
  `long_lines` (read its docstring only).
- **Steps:**
  1. NFL first: its snapshot is `MEMORY/odds_props.json.gz` on the NFL memory branch, so `memory()` can read it. Where
     a player/stat has an app line, use that line instead of Polymarket's and label it with the app name.
  2. NBA: its snapshot lives in the Actions cache, not the memory branch.
- ⛔ BREAKPOINT (NBA part): the lineup builder can't reach the NBA snapshot. Stop after the NFL part; mark `[!]` "NBA
  needs the bot to also save odds_props.json.gz to its memory branch" (that change is in `nba_predictor/odds.py`
  `SNAP`, and it costs repo size, so it is the user's call).
- ⛔ BREAKPOINT: if the NFL snapshot isn't on the memory branch yet (the Picker hasn't run with `ODDS_API_KEY`), stop.

### D2. [!] NBA defender matchups (stats.nba.com), back-tested
- [!] run on request.
- **Why:** team-level matchups and player-vs-team history added almost nothing (+0.2% on points at best). Who actually
  guarded the player may.
- ⛔ BREAKPOINT: this needs network access to stats.nba.com, which often blocks cloud IPs, and a back-test over past
  seasons. Run it only when the user asks for it by name. Otherwise mark `[!]` "run on request" and stop.

---

## Needs the user (skip; nothing for Claude to do)
- **Odds API plan.** The free plan (500 credits a month) is shared by the NHL, NBA and NFL bots, all paced (NBA 40%, NFL 30%, NHL 30% of the daily share). About $30/month buys
  20K credits; check the current price. No code changes: the pacing reads the credits left.
- **`ODDS_API_KEY` secret.** Must be set in the repository's Actions secrets for the App Lines tabs to fill in.
- **Second Daily Lineup refresh (~8 AM Central).** This is a scheduled task in claude.ai, not repository code.
- **NFL betting stays on app props only.** Polymarket NFL betting is paused until the sides model shows an edge.

## Done
- Old unused dashboard data files deleted (Dec 6). Chalkboard dropped.
- NHL Odds API fetch put on the shared credit pacing (Dec 6).
- College spread sign fix, NHL favourite −1.5 pause, NBA weak-stat filter on app slips (Dec 5).
