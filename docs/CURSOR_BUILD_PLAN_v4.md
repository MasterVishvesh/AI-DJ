# AI Live DJ: Build Plan v4 (finish the prototype)

**Status:** Steps 0 to 8 and 7D/7E are done (analysis, windows, offline mixer, decision engine v0). This file replaces v3. Use ONLY this file; ignore older versions.

Workspace folder: `music Ai`. Reference documents (architecture, PDFs on DJ reels, `reference_mixes_notes.csv`) are in `docs/` and `data/reference_mixes/`.

## Goal of the prototype (definition of done)

`python -m aidj.app --playlist "<folder or .m3u or .txt>"` must:

1. Load the playlist automatically, analyze songs it has not seen (in the background), and start playing as soon as the first songs are ready.
2. Mix songs automatically, one after another, using the planned windows and moves, with no manual steps.
3. Play every song in the playlist once (a "round"), then **loop forever** into the next round until I stop it manually.
4. **Not repeat the same series.** Each round has a different order, different window lengths, different entry points where a song has several, and a varied choice of moves.
5. Pick up songs added to the playlist while playing.
6. Never go silent by accident, never clip, never crash in a 60-minute soak test. Show what is playing and what comes next (web page), and let me skip, pause, stop, and rate the last transition.

## Critical path and cut list (we are short on time)

Do these in order. P0 = needed for the prototype. P1 = quality. P2 = only if time remains.

| Step | What | Priority |
|---|---|---|
| 7F | Final window rules and usable-grid fix | P0 |
| 8B | Move library, tempo meeting point, move chooser | P0 (cut buildup_drop first if short) |
| 9 | Session engine: playlist, background analysis, set planner (rounds, loop, variation), offline dry run | P0 |
| 10 | Live player (real time, render-ahead, fallbacks, CLI controls) | P0 |
| 11 | Control API and web page | P0 (CLI-only is the fallback) |
| 14 | Hardening, soak test, README, demo | P0 (light version) |
| 12 | Reproduce the reels (tune move settings against real DJ mixes) | P1 |
| 13 | Learn from my ratings (tune weights) | P2 |

If time runs out: skip 12 and 13, skip buildup_drop and energy arcs, and use the CLI instead of the web page.

---

# PART A: Project rules (paste into the agent rules file, for example AGENTS.md)

## Project

An **AI Live DJ** in **Python 3.11+**. It plays music continuously and mixes any song into the next, including different styles. Everything runs locally. Three separate jobs: understand the song (analysis), decide the mix (decision engine and set planner), play the mix (audio engine). The C++ audio core comes much later.

## Architecture (layers)

1. Ingestion: decode, loudness-normalize, file hash, register.
2. Analysis (fast tier): beats and fitted grid, local tempo map and reliable stretches, key, energy, sections, vocal activity, drum and bass drops, CLAP embedding. Stems (Demucs) are a slow background tier and are always optional.
3. Feature store: SQLite (`sqlite3`), NumPy similarity search, file cache.
4. Decision engine: match quality between two songs and the choice of move (rules now, learned later).
5. Set planner (new): decides the order, windows, lengths and moves of a never-ending set made of rounds.
6. Audio engine: Rubber Band time-stretch, moves, mixer, render-ahead timeline, live player.
7. API, web page, feedback.

## Principles (always follow)

- Understanding, deciding and playing stay separate and talk through typed data (`SongProfile`, `Window`, `Play`, `MixPlan`).
- Heavy work (analysis, stems, rendering) runs ahead of playback. The audio callback only copies prepared samples.
- Nothing ever waits for stems. Nothing ever waits for analysis of a song that is not ready: only songs with status `ready_fast` or `ready_full` can be chosen.
- Trust the fitted beat grid (`grid_bpm`, local tempo map), never the rounded display BPM. Beat-match only inside reliable stretches.
- A transition lasts **3 to 15 seconds in total** (default about 4 bars, 7 to 8 s). Drop moves include a short lead-in. A deliberate dip of 100 to 200 ms before a drop is allowed; accidental silence is not.
- Songs are played as **windows** (about 28 to 52 bars, roughly 1 to 1.5 minutes), not in full. A song can have several windows and can be reused.
- Both songs share the tempo change: meet in the middle, at most 6 percent each side.
- Key detection is weak on this music: use it as a soft score weighted by confidence (ignore below 0.25).
- CLAP similarity scores sit in a narrow band; compare candidates relatively.
- Lean: one option per component, install only what the current step lists, switch only if my test fails. Keep PC limits in mind (i5-8250U, 12 GB RAM, no GPU): background work at below-normal priority, 2 threads for Demucs.
- File names contain Devanagari and full-width characters; all file, log, CSV and database handling must be UTF-8 safe on Windows.

## Tech (final choices)

Beat This! (librosa fallback), librosa chroma (key), CLAP via transformers, Demucs (background only), Rubber Band via pyrubberband (`tools/rubberband`), SciPy and NumPy for filters and effects, `sqlite3`, `sounddevice` (Step 10), FastAPI and uvicorn and websockets (Step 11), scikit-learn and joblib (Step 13 only).

## Folder structure (additions marked new)

```
aidj/
  ingest/ analyzer/ store/ decision/ engine/ (moves.py new) pipeline.py
  session/ (new)  playlist.py  queue.py  planner.py  dryrun.py
  live/    (new)  player.py  timeline.py  controls.py
  api/     (new)  server.py
  app.py   (new)
ui/ (new)  index.html
scripts/  data/reference_mixes/  data/output/  tests/
```

## Coding rules

- Read the existing code first; reuse the decision engine, window finder, offline renderer, time-stretch and pipeline. Do not rewrite working modules.
- Type hints, short docstrings, `logging` (no bare print in library code), no absolute paths, settings in config.
- Every step ends with tests; a step is not done until its acceptance check passes. Keep all existing tests green.
- Do not add features that belong to a later step. Report assumptions in the answer and the README.

## Findings to remember

- Beat tracker times sit on a 20 ms grid; use the fitted grid BPM. Songs have real tempo changes, doubled beats, and drifting endings.
- Library: 60 songs (about 4 hours), 51 usable grids in the first report; median analysis 40 s per song; stems about 4 to 5 minutes per song on this PC.
- Transitions: clean bass swap works; 12 to 15 s overlaps felt too long; 4-bar vocal-aware versions preferred; short skips (Fortuner, Gori Nache) sounded natural.
- Real DJ reels (second PDF): drop moves about 1.4 s, low-cut layer then bass swap about 5.6 s, build-up and drop about 12.5 s; key clashes are masked with echo and a hard cut, not crossfaded; both songs are stretched about 5 percent toward a middle tempo. Their tempo numbers are on librosa's coarse grid (about 3 percent accuracy).
- My windows: end times sit on a sustained drum-plus-bass drop (3 of 4 songs); no fixed bar count fits; windows are about 31 to 41 bars.

---

# PART B: What is done

Setup, ingestion, beats and fitted grid, local tempo map and reliable stretches, key and energy, structure, stems and vocal activity, CLAP embeddings, analysis pipeline, 60-song dataset report, offline mixer (Rubber Band, bass swap, vocal-aware overlap, tempo glide), context renders and position map, rating tool, decision engine v0, play windows and annotation tool, drum-plus-bass drop detector, lead-vocal mode. 82 tests pass.

---

# PART C: Steps

## STEP 7F: Final window rules and usable-grid fix (P0)

```
Install nothing new.

Evidence (Step 7E, four annotated songs): my end times sit on a sustained drum-plus-bass drop within one bar for 3 of 4 songs (Hero Honda 0.0 s, Gori Nache 0.0 s, Fortuner +1.0 s; SOLID BODY misses by 3.2 bars). No fixed bar length (32, 36, 40, 48) fits. For starts, the first reliable grid fits 2 of 4; the last vocal offset before my start fits 3 of 4 but is measured from my annotation, so a new song cannot use it. The current proposals use a fixed 40 bars and start Gori Nache at 0:00 although its intro is beatless and a break runs about 0:15 to 0:35.

1. window_options(profile) returns a list of windows, each with start, ordered end_candidates, entry_type (intro or hook), and the evidence used.
   - Window 1 (intro entry): start = the first phrase boundary inside a reliable stretch of at least 16 bars that begins after any detected beatless intro or break has ended. End candidates = sustained drum-plus-bass drops (reuse the Step 7E detector) between 28 and 52 bars after the start; fallback = start plus 40 bars; keep the window inside reliable regions where possible; never longer than 52 bars.
   - Window 2 (hook entry, only if the song has a breakdown): start = the first sustained drum-plus-bass return (the drop) after the first breakdown, on a downbeat; end candidates as above, counted from that start.
   - Every window has at least 24 bars.
2. Check against my four annotations (Fortuner, Hero Honda, SOLID BODY, Gori Nache): print start and end error in seconds and bars for window 1 and window 2, and how many are within one and within two bars.
3. Null test: for the drum-plus-bass drop rule and for the vocal-offset idea, print how often a random time in a song falls within one bar of such an event, so I can see whether 3 of 4 beats chance.
4. has_usable_grid = reliable_share >= 0.6 AND at least one reliable stretch of 16 bars or more. Re-run it on all 60 songs and print the songs whose flag differs from the 7E rule (expected: Le Le Maza Le and Haldi Lagegi become False again; Naacho Naacho, Byah Di Anpadh Hali Ke, Hum Toh Hain Cappuccino and Gori Nagori viral dance stay True).
5. Save window 1 and window 2 for every usable song in mm:ss and bars to data/output/windows_v1.csv and print the four annotated songs. Hold-out songs are only reported, never used to adjust the rules.

Acceptance: tables print; tests cover window_options on synthetic data (beatless intro, breakdown, no drop so the 40-bar fallback, short song), the drop detector and the new flag; existing tests pass.
```

**You check:** the proposed windows for the four songs look close to your own times.

## STEP 8B: Move library, tempo meeting point, move chooser (P0)

```
Install nothing new. Stems are optional for every move.

Evidence from real DJ reels (approximate, keep every setting in config): drop moves about 1.4 s; low-cut layer then bass swap about 5.6 s; build-up and drop about 12.5 s. Every transition in this project must total 3 to 15 seconds; drop moves include a short lead-in.

1. aidj/engine/moves.py with renderers that return audio plus a log of their parameters:
   a. lowcut_layer_bass_swap: B enters through a 4th-order Butterworth high-pass (default 320 Hz) over A's drums and bass for 2 to 4 bars (default 4 bars, about 7 to 8 s), then a bass swap on a bar line, then A fades out.
   b. filter_sweep_bass_kill_drop: a high-pass sweep on A over 1 to 2 bars (3 to 6 s total with the drop), A's lows killed for about 150 ms right before the bar line, B enters at full level on beat 1.
   c. echo_cut_drop: half-beat delay plus reverb plus high-pass on A for about 1 to 2 bars, a hard fader cut over about 50 ms, the reverb tail rings about 0.3 s, B drops solo on the next downbeat. For clashing keys or a weak grid.
   d. buildup_drop (cut first if short on time): a 4 to 8 bar build (up to 15 s): high-pass sweep and echo on A, B's percussion quietly rolling in underneath, A's vocals echo out, B's hook drops on beat 1; optional tempo ramp toward B, at most 6 percent.
   e. long_crossfade: 8 to 15 s equal-power fade without tempo lock, for similar melodic songs or songs with no usable grid.
2. Tempo meeting point: for beat-matched moves the target tempo is the mean of the two local BPMs (after half-time or double-time alignment); stretch both songs toward it, at most 6 percent each. Beyond that use echo_cut_drop, buildup_drop or long_crossfade. Each song window uses one continuous time map: entry ratio, glide to 1.0 over 8 bars, steady in the middle, glide to the exit ratio over the 8 bars before the next transition. Report both stretch percentages.
3. Move chooser inside the decision engine, logged for every transition, with randomness among the allowed moves and never the same move more than twice in a row: small tempo gap, OK key and both grids usable gives lowcut_layer_bass_swap; a gap of 4 to 12 percent uses the meeting point; a key clash (Camelot distance above 2, both confidences above the threshold) or a weak grid gives echo_cut_drop; a strong energy rise or a cross-genre pair with a clear hook in B gives buildup_drop; a gap over 12 percent after the meeting point, or no grid, gives echo_cut_drop or long_crossfade; a similar melodic vibe gives long_crossfade. Allow a 100 to 200 ms dip before a drop.
4. Transitions happen from the chosen end of A's window to the start of B's window (use window_options from Step 7F).
5. Re-render ten transitions (the six earlier pairs and four new pairs from the library) with the chooser, with context files and the position map, named with -moves.

Acceptance: no clipping; beat-matched moves keep beats within 10 ms through the overlap; for drop moves B's first beat lands within 10 ms of A's bar line; each transition is 3 to 15 s; tests for each move on synthetic audio; existing tests pass.
```

**You check:** listen to the ten files. Tell me which moves sound good, wrong, or too abrupt.

## STEP 9: Session engine, the conductor (P0)

```
Install nothing new. Build the part that decides the whole never-ending set, and test it offline before any real-time audio.

1. aidj/session/playlist.py: load a playlist from a folder (recursive), a .m3u/.m3u8 file, or a .txt file with one path per line. Ignore non-audio files, skip missing files with a log line, deduplicate by file hash and by the near-duplicate groups already stored. UTF-8 safe. watch(): poll every 10 s for added or removed files and report changes.
2. aidj/session/queue.py: a background analysis queue. Song status in the database: queued, analyzing, ready_fast, ready_full, failed (add a status column; states survive a restart; resume on start; never analyze the same hash twice). Run the fast tier in a separate below-normal-priority process, newly added or next-likely songs first; stems afterwards, 2 threads, optional. Add a watchdog: if a stage takes more than 5 times its median, log it and retry once (one stage stalled for 511 s once and never repeated).
3. aidj/session/planner.py, class SetPlanner(library, decision_engine, seed). It is online: it plans one Play ahead of the current one. A Play = song, window, entry move, planned exit. Rules:
   - Rounds: a round contains every ready song once. Choose the next song from the unplayed songs of the round when any is ready; if none is ready, reuse a played song with a different window; when the round is complete, start a new round. The last song of a round flows into the first song of the next without a gap; never pick the song that is currently playing.
   - Choice: match quality from the decision engine, then pick randomly among the top 3 weighted by score (softmax, temperature about 0.15). Penalties: the same pair (A then B) seen in the last 2 rounds (strong, effectively excluded when alternatives exist); a song played in the last min(5, n/2) plays; the same move 3 times in a row.
   - Variation of length: pick the end of the window from the end candidates by class: short (28 to 34 bars), medium (35 to 44), long (45 to 52). A strong match to the next song makes long more likely, a weak match makes short more likely; add random jitter.
   - Variation of entry: round 1 uses window 1; later rounds alternate between window 2 (hook entry) and window 1 with a different end, when a song has both.
   - Optional flow arcs (default on, setting): every 4 to 6 plays choose rising, falling or plateau for the target energy; the energy score follows it.
   - Handles playlists of 1, 2 and 3 songs (different windows and moves each time) and songs becoming ready or failing mid-set.
   - Deterministic with a seed; the seed is logged.
4. aidj/session/dryrun.py: `python -m aidj.session.dryrun --playlist X --minutes 20 --seed N --out data/output/dryrun.wav` renders the set offline with the same planner and moves (not real time) and writes data/output/set_log.csv: round, order, song, window start and end in mm:ss and bars, entry move, transition seconds, both stretch percentages.
5. A short report script that compares two rounds: share of identical consecutive pairs, order distance, spread of window lengths, moves used.

Acceptance (tests): every song plays once per round; with 8 or more songs round 2 shares at most 30 percent of the consecutive pairs of round 1; window lengths vary; moves vary; playlists of 1, 2 and 3 songs run for 3 rounds; a song that is not ready is never chosen; same seed gives the same set; the watcher sees a file added mid-set; existing tests pass. Also run a 20-minute dry run on the 60-song library and report the render speed (minutes of music per minute of CPU) and the share of beat-matched transitions.
```

**You check:** listen to the dry-run WAV. Is the order sensible? Are the song lengths varied? Is round 2 clearly different from round 1?

## STEP 10: Live player (P0)

```
Install now (only for this step): sounddevice.

Build real-time playback on top of the planner and renderer from Steps 8B and 9.

1. aidj/live/timeline.py: a master timeline that the producer thread fills ahead of the playhead. For each Play it renders the song window with its time map (entry ratio, glide, exit ratio) and sums the transition overlap at the planned sample position. Keep at least 30 seconds rendered ahead; drop audio that has been played; limit memory.
2. aidj/live/player.py, class LivePlayer: a sounddevice output stream whose callback only copies from the timeline (no disk, no model, no allocation of large arrays). Producer thread renders ahead, the planner is asked for the next Play when the current one starts. Start: play the first ready song at once with a 1 to 2 s fade-in. Loop forever into new rounds until stop().
3. Never underrun. If the next Play is not rendered a safe margin before it is needed: extend the current song up to its maximum end (or the song's end), then use long_crossfade to any ready song; if nothing is ready, keep the current song going. Log every fallback and measure render speed; warn when it is below 3 times real time.
4. aidj/live/controls.py and CLI `python -m aidj.live.player --playlist X [--seed N] [--device ID] [--list-devices] [--null-output out.wav] [--once]`: keys p pause or resume, n skip (quick move at the next bar boundary within 4 s), s stop (2 s fade-out), l toggle loop, r rate the last transition (1 to 5 and tags, saved with the transition log), q quit.
5. Playlist changes while playing: songs added to the folder are queued and join once ready_fast; removed songs finish their current window and are not chosen again.
6. Use low latency settings suitable for a weak CPU (larger block size, high latency setting) and the background analysis queue at below-normal priority; log CPU load.

Acceptance (tests): a null-output mode renders in real time speed to a WAV; a 15-minute soak with 6 synthetic songs shows no gaps (no zero-run longer than 50 ms outside intended dips), no clipping, transitions within one beat of plan, at least 3 rounds with different orders; simulated slow rendering triggers the fallback and playback continues; skip, pause and stop work; a song added mid-play joins; existing tests pass.
```

**You check:** play the 60-song playlist through speakers for 15 to 20 minutes. Note any glitch (time and what you heard), awkward moves, and whether it feels like a DJ.

## STEP 11: Control API and web page (P0, CLI is the fallback)

```
Install now (only for this step): fastapi, uvicorn, websockets.

1. aidj/api/server.py (FastAPI) runs in the same process as the LivePlayer: GET /state; POST /play, /pause, /skip, /stop, /loop; POST /mood (energy preference 0 to 1, passed to the planner as the target energy); POST /playlist (path); POST /songs (add a file path); POST /rate (1 to 5 plus tags for the last transition); WebSocket /ws that pushes the state about 4 times per second.
2. ui/index.html (plain HTML and JS, no build step): now playing with a progress bar showing the window and the planned exit, next song with its planned move and a countdown to the transition, the queue with status badges (queued, analyzing, ready_fast, ready_full, failed), round number, buttons for play, pause, skip, stop, loop, an energy slider, a playlist path box, add-song box, and rating buttons with tags.
3. aidj/app.py: `python -m aidj.app --playlist X [--port 8000] [--seed N]` starts engine and server and opens the browser.

Acceptance: TestClient tests for every endpoint and the WebSocket; manual check: start the app, hear the mix, see the state update, skip and rate, add a song while playing.
```

**You check:** use the page for 10 minutes. Anything confusing or missing?

## STEP 14: Hardening, soak test, README, demo (P0, light version)

```
Install nothing new.

1. Errors: a failed or unreadable song is skipped with a log line and a UI warning; one bad song never stops the set. Wrap the producer thread so an exception is logged, the current song continues, and the thread restarts.
2. Unicode: test with file names that contain Devanagari and full-width characters on Windows (playlist, database, logs, CSV, UI).
3. Soak: an offline dry run of 60 minutes on the 60-song library (not real time) and a 30-minute live null-output run; report memory growth, underruns, fallbacks, clipping, and repeated pairs per round.
4. Housekeeping: a config file for settings (window bars, transition limits, move weights, seed), a command to clear the cache and old stems, rotating logs, and a clear message when Rubber Band is missing.
5. README: what it is, architecture diagram, how to install, how to run (CLI and web page), playlist formats, controls, how the set avoids repeating, known limits (CPU-only PC, weak key detection, regional-music beat errors), troubleshooting.
6. Demo: scripts/demo.py renders a 10-minute showcase set from the library with a fixed seed and a set_log.

Acceptance: all tests pass; the soak runs report no crash and no clipping; the README steps work on a clean checkout.
```

## STEP 12: Reproduce the reels (P1, tuning against real DJ mixes)

```
Install nothing new.

Folders: data/reference_mixes holds the DJ reel audio files, the original songs, and reference_mixes_notes.csv (times, tempo changes, move, measured events, trust notes). List the folder first, match originals to the notes by title and duration, and report anything missing. Keep this folder out of git.

1. scripts/reproduce_reel.py: for each reel, cut the original songs at the source times in the notes, render our version of the same transition with the matching move (filter_sweep_bass_kill_drop, echo_cut_drop, lowcut_layer_bass_swap, buildup_drop) and the same target tempo, and compare it with the real reel: bass, mid and high band energy curves, spectral centroid, RMS, the time of the drop relative to the blend start, and the transition length. Print a score per reel and per measure, with plots saved to data/output.
2. Tune the move settings (high-pass cutoff, sweep length, bass-kill length, build length, tempo ramp) by a small grid or random search that minimizes the distance to the reels. Hold one reel out and report how it scores with settings fitted on the others.
3. Write the best settings to config as new defaults only if the hold-out score does not get worse; otherwise report and keep the old defaults.
4. Remember the trust notes: tempo numbers are only good to about 3 percent and some source times do not fully cover the reel.

Acceptance: a score table for all reels that could be matched; tests for the comparison measures on synthetic audio; existing tests pass.
```

## STEP 13: Learn from my ratings (P2)

```
Install now (only for this step): scikit-learn and joblib.

Use the transition log (ratings, tags, features) from the rating tool and the live player.
1. scripts/build_rating_dataset.py: one row per rated transition with the pair features (tempo ratio, key score and confidence, relative vibe score, energy step, vocal state at exit and entry, move, overlap seconds, window position) and the label (rating, tags).
2. scripts/tune_weights.py: with at least 30 ratings, fit a regularized logistic or ridge model to the ratings, print the learned weights next to the current defaults, and write them to config only with --apply. Exclude hold-out songs from fitting and use them for evaluation. With fewer than 30 ratings print how many more are needed.
3. With 200 or more ratings, train a small gradient boosting scorer, save it with joblib, and add LearnedV1Engine that re-ranks candidates (falls back to the rules when no model exists). scripts/compare_engines.py renders the same songs with both engines for A/B listening.

Acceptance: tests on a synthetic rating log; with no model the engine behaves exactly like the rules; existing tests pass.
```

---

# PART D: Backlog after the prototype

Stems only for the windows that will play, stored smaller; a per-song beat grid correction tool; hook and highlight scoring; a short-hook mashup mode; MERT if CLAP neighbours look wrong in listening; an LLM advisor for text-only suggestions; GPU path; C++ JUCE audio core behind the same interfaces; packaging as a desktop app.

# Appendix: Tips for working with the agent

- One step per chat. Say: "Use only CURSOR_BUILD_PLAN_v4.md. Do Step N only, then stop."
- Ask it to run the tests and fix failures before it says the step is done. Commit after each passing step.
- If a library is painful to install, stop and report; do not fight it.
- Send me the printouts and your listening notes; I tune the next prompt from them.
