# AI Live DJ: Quality Reset v4c

Use these prompts one at a time, in a new chat each, and restart the app after each step. This file comes after `CURSOR_FIX_PLAN_v4b.md` (F1 to F8 are done). It replaces the G1 to G3 prompts I sent in chat; G1 and G2 are included below as Q5 and Q6, and G3 is replaced by Q0.

**Keep:** the first song of a run starts at 0:00; files dropped into the playlist play next; Play next and Skip stay beat-aligned; the beat-lock check and the continuous tempo curve stay.
**Changed by this file:** the default join policy becomes by_move (fixed 10 to 15 s stays selectable); the fixed "+10 s" song extension is replaced by adaptive lengths; the outgoing song keeps its own tempo by default.

## What I heard from the listening test

Songs mix but not in sync or cleanly; the playing song and the incoming song both sound wrong during a join; a fixed 10 to 15 s join looks like a mess; songs feel short; the app lags.

## Likely causes in the code (to confirm with Q0)

1. `long_crossfade` is a 12 s fade with no tempo lock, and most plan-only moves were echo cuts and long crossfades; two songs at different tempos fight for 12 s.
2. Only about 13 songs have stems, so vocals overlap in most joins.
3. Both songs are tempo-glided (meet in the middle), so the playing song's speed changes before every join.
4. Rounds force every song to play once, so late in a round the leftover songs get poor matches.
5. The grid can be wrong near endings, and the exit is pushed 10 to 15 s later into the outro.
6. The stem job may run while the set plays and compete for the CPU; the page sends the whole queue every tick.

## Order

| Step | What | Why |
|---|---|---|
| L1 | System logging: complete run logs, join dossiers, report and zip | Lets me see every join and the whole app in every later test. Run this first |
| Q0 | Diagnostics: click overlay on joins, join audit, lag audit | See the real cause before changing more |
| Q1 | Safe-by-default joins | Biggest effect on "not in sync" and "mess" |
| Q2 | Adaptive song length | Songs feel short |
| Q3 | Softer rounds, quality floor, curated demo playlist | Avoid forced bad pairs |
| Q4 | Lag fixes | Page and CPU |
| Q5 | Stereo rendering | Sound quality |
| Q6 | Slimmer stems and idle mode | Disk and CPU |

---

## L1: System logging (run this first)

```
Install nothing new (standard logging, json, csv, gzip). Keep set_log.csv working (generate it from the same data) so existing scripts do not break.

Goal: after any run I must be able to read the logs and know, for every join, at what time which songs were mixed, at which positions, with which beats, move and length, and why; and I must see how the whole app behaved.

1. Run folder. Every run (live player, app, dry run, plan-only) creates data/logs/RUN_ID/ where RUN_ID = YYYYMMDD-HHMMSS-sSEED. All files UTF-8:
   - run_manifest.json: schema_version, start and end time, mode (live, dry-run, plan-only), seed, command line, python and package versions, git commit if available, CPU count and RAM, a settings snapshot (join_policy, tempo_mode, length_mode, floors and so on), the playlist path and the song count by status.
   - events.jsonl: one JSON object per line for every event in the catalog below.
   - plays.csv: one row per play. joins.csv: one row per join (flat, spreadsheet friendly). joins/JOIN_ID.json: the full dossier of a join (arrays that do not fit a CSV row).
   - perf.csv: one row every 5 s. summary.md: written when the run ends or is stopped.
2. Common fields on every events.jsonl line: v (schema version), ts (ISO time with milliseconds and time zone), run, mix_t (seconds on the master output timeline, null when not playing), lvl, ev (event name), and where relevant play, join, song (first 8 characters of the file hash) and title. Times are seconds with 3 decimals unless a name says mm:ss. Song positions are in the original file's time unless the name ends in _out (master output time).
3. Event catalog (ev name: fields in data):
   - run.start, run.stop (reason); config.changed (key, old, new, source: page, cli or file).
   - playlist.loaded (path, count, skipped with reasons); playlist.changed (added, removed).
   - song.status (song, status, seconds spent, error text if failed); analysis.stage (song, stage, seconds, retry); stems.job (state: started, paused, resumed, finished; song; seconds; reason).
   - plan.candidates: play, round, current song, the top 5 candidates with total score and its parts (tempo, vibe raw and relative, energy, key and key confidence, penalties for pair, recent song and repeated move), the chosen one, its pick probability, and the random draw index.
   - plan.window: play, song, window id, entry type, entry_point, main_start, end candidates, chosen end, the reason, solo seconds, bars, and the reliable stretch it lies in.
   - join.planned, join.rendered, join.downgraded (from, to, reason: beat lock, unknown vocals, tempo gap, reliable stretch, quality floor, user), join.started and join.finished (with mix_t and measured values).
   - play.started, play.ended (song, window, solo and audible seconds); round.started, round.ended (plays, postponed songs).
   - user.action (play, pause, resume, skip, play_next, stop, loop, mood, join_policy, add_song) and user.rating (rating and tags).
   - player.underrun (mix_t, duration); player.fallback (reason, action); player.lookahead (minimum and median over the last interval); render.timing (join or play, stage seconds, cache hit); warn.* and error.* (message, exception type, traceback, component).
4. Join dossier (joins/JOIN_ID.json, and the key fields as one row in joins.csv): join_id; play numbers, titles and song ids of A and B; move, policy, tempo_mode, the reason for the move and for the length; length in seconds and bars; mix_t of the overlap start, the takeover and the exit; for each song: start and end of the overlap in file time and in output time, the section label at those points, local BPM, grid BPM, the stretch ratio at the start, middle and end of the overlap, whether the overlap lies inside a reliable stretch, beat quality, vocal knowledge (stems, estimate or unknown) with mean and maximum vocal activity in the overlap, key, Camelot code and key confidence, mean energy; for the pair: tempo ratio, vibe score raw and relative, match quality, Camelot distance, energy step; beats: the beat times of A and of B inside the overlap mapped to output time (ms), the first downbeat of each in output time, and the beat-lock error (maximum and median, ms); audio stats of the rendered overlap: peak, RMS, bass share, clipped samples, render time.
5. plays.csv columns: play, round, song, title, window id, entry type, entry_point, main_start, planned end, exit (each in seconds and mm:ss of file time), solo seconds, audible seconds, bars, entry ratio, exit ratio, and the mix_t at which the song starts and ends on the master timeline.
6. perf.csv every 5 s: mix_t, look-ahead seconds, CPU load, process memory, underruns so far, stem job state, analysis queue length, render time of the last join.
7. Rules: nothing is logged inside the audio callback (it only increments counters that the producer thread logs); use a queue and a background writer thread; a logging failure must never stop playback; flush every 2 s and on exit; INFO by default, DEBUG optional; rotate events.jsonl at about 5 MB per file; keep the newest 20 runs and gzip older ones; dry run, plan-only and live modes use the same writer.
8. Tools:
   - python -m aidj.logs.report RUN_ID writes data/logs/RUN_ID/report.md with: (a) a timeline in mix time (mm:ss): song, window, entry, exit, solo seconds; (b) a table of every join: mix time, A title and exit position, B title and entry position, move, length, tempo ratio, local BPMs, beat-lock error, vocal state, reason; (c) risky joins (a non-beatmatched blend longer than 4 s, unknown vocals with a blend over 4 s, beat-lock error over 10 ms, downgraded joins, joins outside reliable stretches); (d) fallbacks, underruns and warnings; (e) analysis and stem job totals; (f) the settings snapshot.
   - python -m aidj.logs.pack RUN_ID writes RUN_ID.zip (manifest, events.jsonl, CSVs, joins/, perf.csv, summary.md, report.md; no audio) to share with me.
   - python -m aidj.logs.join RUN_ID JOIN_ID prints one dossier in readable form and, if the audio exists, writes the 40 s context clip with the click overlay.
9. Document the schema in docs/LOG_FORMAT.md (every event name, its fields, units and an example line) and keep a schema_version.

Acceptance (tests): every run mode writes the full folder; every event line is valid JSON with the common fields; required fields exist for each event type; joins.csv rows match the dossiers; the audio callback contains no logging calls (test with a counter or a static check); a failing log writer does not stop playback; rotation and retention work; report.md and the zip are produced for a dry run and for a live null-output run; existing tests pass. Run a 10-minute null live run and a 20-minute dry run and report the log size and the overhead (CPU and look-ahead before and after).
```

**You check:** open `report.md` of a run. Can you find every join and understand why it happened?

## Q0: Diagnostics (no behaviour change)

```
Install nothing new. Change no rule. Use the L1 run logs and join dossiers as the data source where they exist.

1. scripts/join_clicks.py: for any join (play index in set_log.csv, or the last N joins of a live run) write a 40 s file with the join in the middle and a click overlay: the outgoing song's beat-grid clicks as a high tone and the incoming song's grid clicks as a low tone, mapped through the same time maps as the audio. Also write the same join without clicks. Print for the join: both local BPMs, stretch ratios, move, length in seconds and bars, tempo mode, whether each song is inside a reliable stretch during the overlap, whether vocal activity is known (stems) for each song, beat-lock error (max and median), and where the exit and entry fall in each song (mm:ss and percent).
2. Join audit from the set logs of a 20-minute dry run and of the plan-only simulation: share of joins per move and per length; share with unknown vocals; share where the overlap lies inside a reliable stretch; the distribution of tempo gaps; share of joins that were downgraded by the beat-lock check; share that are long_crossfade; the number of consecutive pairs where both songs have vocals in the overlap and no stems. Print the share of joins I should expect to sound risky (non-locked long blend, or unknown vocals with a blend longer than 4 s).
3. Lag audit: measure (a) the websocket message size and rate with a 70-song queue; (b) the time from pressing Play next or Skip to the state change and to the audio change; (c) CPU load and look-ahead in a 10-minute null live run with the stem job off and on. Print a short table.
4. Pick 6 joins (2 beat-matched, 2 echo cuts, 2 long crossfades) from the dry run and write their click and plain files to data/output/diagnostics/.

Acceptance: the tables and the 12 files exist; tests pass.
```

## Q1: Safe-by-default joins

```
Install nothing new. The beat-lock check, the tempo curve and the reliable-stretch rule stay.

Problem (my listening): mixes sound out of sync or messy; the playing song and the incoming song both sound wrong during the join. Likely code causes: long_crossfade is a 12 s fade with no tempo lock; most songs have no stems so vocals overlap; both songs are tempo-glided so the playing song's speed changes before every join.

1. Default join_policy = by_move. Keep fixed_10_15 selectable.
2. long_crossfade: only when both songs' tempos are within 3 percent AND stem-based vocal activity shows a vocal gap on at least one side during the overlap; at most 8 s. It is never the fallback for pairs that cannot lock. The fallback for those is a drop move: filter_sweep_bass_kill_drop or echo_cut_drop, where the incoming song lands on a bar line of the outgoing song with no overlap and no tempo lock (the incoming song plays at its own tempo from its first downbeat).
3. Unknown vocals (no stems for either song in the join window): allow only drop moves (3 to 6 s) or a short blend of at most 2 bars (about 4 to 5 s) with a low-pass on the outgoing song. No blend longer than 4 s.
4. Tempo mode: tempo_mode = a_master by default. The outgoing song keeps its tempo (no glide on it). The incoming song is stretched to the outgoing tempo during the join and glides to its own tempo over 8 bars after the takeover; no glide if the ratio is within 1.5 percent. meet_middle stays selectable and is limited to gaps of 3 percent or less. Beat-matched moves are allowed up to an 8 percent gap; above that use a drop move without tempo lock.
5. Print per join: move, length, tempo mode, ratio, vocal knowledge (stems or unknown) and the reason the move was chosen.
6. Re-render the same 8 pairs under the old defaults and the new defaults, with 40 s of context, into data/output/ab_quality/.

Acceptance: tests that no join under by_move uses long_crossfade without a tempo lock, that unknown vocals never get a blend over 4 s, that the outgoing song's tempo curve is flat under a_master, and that beat lock still holds; existing tests pass.
```

**You check:** the A/B files. Is the new default cleaner? Which pairs are still bad?

## Q2: Adaptive song length

```
Install nothing new.

Problem: songs feel short. The planner uses a fixed bar range plus a fixed 10 s extension.

1. length_mode = adaptive (default) or fixed_bars (the old behaviour). In adaptive mode the planned end is chosen among section ends: the end of a hook or chorus section, a sustained drum-plus-bass drop, or a vocal phrase end, so that the solo time (from the takeover to the start of the next join) is at least min_solo_seconds (default 75) and at most max_solo_seconds (default 150).
2. Follow the song: if the energy at a candidate end is above the song's median and a later candidate exists within max_solo_seconds, prefer the later one. When the match to the next song is weak, prefer an earlier candidate but never under min_solo_seconds. Add random jitter so rounds differ.
3. Remove the fixed +10 s extension. The exit follows the join geometry (exit = planned end plus the join length).
4. Report per play: solo seconds, audible seconds, bars, and why this end was chosen. The first song of a run still starts at 0:00.

Acceptance: tests with synthetic section maps (short song, long song, no candidates so fallback, weak and strong match); the 20-minute dry run reports the distribution of solo seconds; existing tests pass.
```

**You check:** do songs now play long enough? Too long anywhere?

## Q3: Softer rounds, quality floor, curated demo playlist

```
Install nothing new.

Problem: a round must play every song once, so late in a round the leftover songs get poor matches and the set is forced into bad joins.

1. Soften the round rule: every song plays at least once every 3 rounds, but a song may be postponed (up to 2 rounds) when its best match is poor. Prefer candidates above a match_quality floor (setting, default 0.45). If no candidate is above the floor, use a drop move rather than a blend.
2. Report per round: share of beat-matched blends, drop moves, postponed songs, and the lowest match quality used.
3. Curated mode: scripts/make_curated_playlist.py writes an .m3u of the best songs for a demo: beat_quality at least 0.8, a usable grid, grouped into tempo bands (for example 100 to 115, 120 to 135, 135 to 150), with a mix of genres by embedding distance, 20 to 30 songs. Add python -m aidj.app --playlist demo.m3u as the normal way to run it.
4. Print the curated list with BPM, key confidence and beat_quality.

Acceptance: tests that postponed songs return within 3 rounds, that the floor is respected, and that the curated list only contains songs meeting the criteria; existing tests pass.
```

**You check:** play the curated playlist for 15 minutes. This is the best demo setup.

## Q4: Lag fixes

```
Install nothing new. Use the Q0 lag audit to choose what to fix first.

1. Page: send only changes in the queue (not all 70 rows every tick), 2 updates per second, smaller payload; render the queue lazily; acknowledge every button press on the page within 200 ms ("working...") before the action completes.
2. Stem job: add --no-stems and a switch on the page (running, paused, off). Default: paused while playing, running when paused, stopped or idle.
3. Add a performance strip on the page: look-ahead seconds, CPU load, stem job state, compute time of the last join.
4. Measure again with the page open (simulated websocket client): a 10-minute null live run with the stem job off and on. Report CPU and look-ahead before and after.

Acceptance: tests for the diff updates, the stem switch and the acknowledgement; existing tests pass.
```

## Q5: Stereo rendering

```
Install nothing new.

The mix is computed in mono, which narrows the sound and can lose content when stereo songs are summed. There is a lot of speed headroom.
1. Make the whole path stereo: decode the cache as stereo, time-stretch both channels with the same time map (keep them phase-locked), apply the same filters and moves per channel, mix, and output stereo in the live timeline, the dry run and the null-output file. Setting render_channels = stereo (default) or mono.
2. Check the older instrumental FLACs for swapped channels (compare with the original mix) and fix any.
3. Re-run the 20-minute dry run and the 20-minute live null run and report render speed, look-ahead minimum, underruns and peak memory next to the mono numbers. If speed falls below 3 times real time or look-ahead below 10 s, tell me before changing anything else.

Acceptance: stereo tests (left and right stay separate, no phase cancellation in the overlap, no clipping); beat lock unchanged; existing tests pass.
```

## Q6: Slimmer stems and idle mode

```
Install nothing new.

About 57 songs still need stems (about 4.3 hours, 10.6 GB).
1. Check which stems code reads at run time. Keep only those (probably vocals and instrumental). If drums and bass are only used to compute features such as drum-plus-bass drops, store those features first and do not keep the drums, bass or other stems. Report the new size estimate and apply it to existing stems only if no code needs them.
2. Idle mode: when the player is paused or stopped, or with python -m aidj.session.queue --stems-only, use all 4 cores for Demucs; go back to 2 threads at below-normal priority when playback starts.
3. Show progress (songs done, hours left, GB used) on the page and in the log; warn when free disk space is under 15 GB.

Acceptance: tests for the keep-list, the thread switch and resume after a restart; existing tests pass.
```

---

## If it still sounds bad after Q1 to Q3

Use only conservative joins: beat-matched blends only for pairs within 4 percent tempo, both songs with strong grids and stems; everything else is a clean cut on a bar line with a short echo. Fewer fancy moves, no broken ones. Combined with the curated playlist this gives a reliable prototype, and the rest can be improved later.
