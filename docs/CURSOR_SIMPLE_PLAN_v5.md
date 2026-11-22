# AI Live DJ: Simple Plan v5 (revert, simple blends, Play next fix)

Run these in order, one per new chat, and restart the app after each. This file replaces the R0, S1 and S2 prompts from chat. The earlier S1 (with the 70 to 110 second range) is cancelled.

## Before you start

1. Let the stem job from H1 finish. Check with `python scripts\check_demo_ready.py` until the last line says READY. Do not switch branches or edit code while the job is running.
2. Keep the PC idle while the stems run.
3. Copy `data\output\demo.m3u` to `data\demo.m3u` (and `data\start_offsets.csv` if it exists), so a branch switch cannot remove them.
4. Copy `data\features.db` to `data\features.db.bak` as a safety copy of the song database.
5. Make a short list of the songs that start with talk, and how many seconds to skip for each (for example: song name, 5 s). You will use it after S1 with `scripts\set_start_offset.py`.

## Order

| Step | What |
|---|---|
| R0 | Revert to the F8 version (nothing deleted; the quality reset stays on a backup branch) |
| S1 | Simple blend mode: songs start from the beginning; exit only when the phrase and sentence are complete; proper blends |
| S2 | Play next and the page show the same song; smoke test |
| H3-lite | Demo script and README (the long soaks are optional) |

Then listen for 15 minutes with the stem job paused.

---

## R0: Revert safely

```
Do not delete anything. Use git only.
1. First check that no stem job or app process from this project is running (list python processes started from this folder). If one is, stop and tell me.
2. Copy data/output/demo.m3u to data/demo.m3u, and data/start_offsets.csv if it exists, before switching branches.
3. Run git status and git log --oneline --decorate -n 60. Find the last commit before the Quality Reset work (Q0 to Q6 and L1): the one where Step F8 was finished (README updated, round comparison, listening pack, 162 tests passed). Show me its commit message and test count.
4. If there is uncommitted work (this includes the H1 changes), commit it to a new branch named quality-reset-backup first.
5. Create a branch named stable-f8 at the F8 commit and check it out. Leave quality-reset-backup and its commits untouched.
6. Run the full test suite and report the total. Then check that the stems in data/stems are still read: print how many songs of data/demo.m3u have stems and vocal activity with this code. Start python -m aidj.app --playlist data/demo.m3u with null output for 60 seconds and confirm it plays and the page loads.
7. If there are no usable commits, stop and tell me. Do not recreate old code by hand.
Report the branch names, the test count and the stem count.
```

## S1: Simple blend mode

```
Install nothing new. Run on the reverted code (branch stable-f8). Add a setting simple_mode, default ON. It overrides the planner. Do not delete the other moves; just do not use them in simple mode.

1. Entry: the incoming song always starts from its beginning (file start), never from a window start, hook or mid-song point. Per-song start offsets: data/start_offsets.csv with columns title_contains,start_seconds. The first matching row applies and the start snaps to the first downbeat at or after the offset. scripts/set_start_offset.py "song name" 5 adds or changes a row, and the queue row on the page shows "starts at 0:05". Songs without a row start at 0:00.
2. Exit: no fixed play length. The outgoing song plays until its phrase and sentence are complete.
   - Search start: the end of its first hook or chorus section, but not before 50 seconds (settings, jittered a little). This is where the search begins, not a limit.
   - Exit point: the first bar line after the search start where the lead vocal has been silent for at least one bar (with stems: lead-vocal mode on the vocal stem), preferring a phrase boundary (8-bar multiple from the song's own start). Never start the blend while the lead vocal is singing. Search forward as far as needed, up to max_play_seconds (default 200).
   - Without stems for the outgoing song: use the nearest section end, sustained drum-plus-bass drop or 8-bar phrase boundary after the search start.
   - If no complete point exists by max_play_seconds: take the next phrase boundary and fade the outgoing vocal (stems) or use the low-pass fade (no stems).
   - If the file would end first: start the blend at the last phrase boundary that leaves at least 12 s before the end.
   - Log the reason for every exit: the search start, where the vocal gap or section end was found, and how many seconds were searched.
3. The only joins in simple mode:
   a. Beat-matched blend (the Step 7B blend): the incoming song's intro enters under the last 4 bars of the outgoing song, high-passed (about 320 Hz), with a bass swap on a bar line, then the outgoing song fades out. The outgoing song keeps its tempo; the incoming song is stretched to it during the join and glides to its own tempo over 8 bars. With stems for both songs, fade the outgoing vocal first. Without stems, use a 2-bar blend with a low-pass fade on the outgoing song.
   b. Fallback when the tempo gap is above 8 percent, the grid is unusable at the join, or the beat-lock check fails: a 2-bar crossfade with a low-pass on the outgoing song, the incoming song starting on a bar line of the outgoing song at its own tempo. Never a hard cut.
4. No drop moves, no echo cut, no buildup, no long crossfade in simple mode.
5. Print per join: both titles, the exit position and entry position (mm:ss), the play length, the exit reason, the blend type, length in bars and seconds, and the tempo ratio.

Acceptance: tests that every join in simple mode is blend a or fallback b; that every incoming song starts at 0:00 or its offset snapped to a downbeat; that with stem-based vocals the blend never starts while the lead vocal is singing; that play lengths can exceed 110 s and are only capped by max_play_seconds; that beat lock holds for blend a; existing tests pass.
```

## S2: Play next and the page in sync

```
Install nothing new.

Problem: after Play next the audio plays one song and the page shows another. The page probably shows the planner's or producer's state, which is 20 to 30 seconds ahead of what is audible.

1. One source of truth: now_playing comes from the audio playhead (frames actually output by the callback) mapped through the timeline's segment list. During a join, now_playing is the song with the higher gain at the playhead. next is the planned next song and changes only on Play next or a dropped file.
2. Play next on song X: the page immediately shows "Next: X, starting at the next beat". The producer discards all rendered audio after the next downbeat of the current song (at most 4 seconds ahead, not the whole look-ahead), renders the join into X from its start, and splices it in. The page switches now_playing to X when the playhead reaches X's takeover. If the render is late, keep the current song going and show "preparing X". The planner then plans the following songs from X.
3. The websocket sends now_playing, next, a pending action and the playhead position; the page shows a countdown to the join. Log a warning when the audible dominant song differs from now_playing on the page for more than 0.5 s.
4. scripts/smoke_app.py: start the real app with null output on data/demo.m3u for 120 s, call pause, resume, skip and Play next through the HTTP API, and assert that the audible song matches the page at 20 sample times, that X is audible within 8 seconds of Play next, that there is no exception in the log and no underrun, and that the process exits cleanly. Also run the full test suite and report the total.

Acceptance: the smoke test passes; tests that now_playing equals the audible song at random playhead positions with a 30 s look-ahead, and that Play next splices within 4 seconds of the next downbeat; existing tests pass.
```

## H3-lite: Demo script and README

```
Install nothing new.
1. scripts/demo.py: render a 10-minute showcase WAV from data/demo.m3u in simple mode with a fixed seed, as a backup recording if live audio fails on the demo day. Print the song order, exit and entry positions, and blend types.
2. Update README.md: simple mode, start offsets and the script, how exits are chosen, Play next, stems, how to run python -m aidj.app --playlist data\demo.m3u, the smoke test, and known limits.
3. Optional if time allows: a 30-minute live null run on data/demo.m3u; report underruns and memory at start, peak and end.
Acceptance: the WAV and README exist; the README steps work on a clean checkout.
```

## Then check by ear

1. Does each incoming song start from its beginning and blend in smoothly?
2. Does each outgoing song finish its sentence before the blend starts?
3. For songs with talk at the start: run `scripts\set_start_offset.py "song name" 5`. Does it skip the talk?
4. Does Play next play that song, with the page showing the same name?
