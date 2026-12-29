# Run log format

`schema_version` is **1**. One run is a folder `data/logs/RUN_ID/` with `RUN_ID` equal to `YYYYMMDD-HHMMSS-sSEED`. Every text file is UTF-8. The same writer is used for a live set, a dry run, and a plan-only run.

The audio callback does not write these files. It may increment a counter. The producer thread is what records underruns, look-ahead, and rendered joins. A new thread does not copy the run on its own; every worker in the process writes into the one run that is open.

## run_manifest.json

Written at the start and updated with `ended` when the run stops.

| Field | Unit |
|---|---|
| schema_version | integer, currently 1 |
| run_id | folder name |
| started, ended | ISO-8601 with milliseconds and a time zone. `ended` is empty until the run stops |
| mode | `live`, `dry-run`, or `plan-only` |
| seed | integer |
| command | the process arguments |
| python | version string |
| packages | versions of numpy, librosa, soundfile, and fastapi when they are installed |
| git | short commit, or an empty string |
| cpu_count | integer |
| memory_mb | process working set at the start, megabytes |
| settings | join policy, tempo mode, length mode, floors, and the sample rate |
| playlist | path given on the command line |
| song_counts | how many songs were in each analysis status |

## events.jsonl

One JSON object per line. The file rotates to `events-001.jsonl`, `events-002.jsonl`, and so on, at about 5 MB. Every line has these fields:

| Field | Meaning |
|---|---|
| v | schema version, integer 1 |
| ts | ISO-8601 time with milliseconds and a time zone |
| run | run id |
| mix_t | seconds on the master timeline, 3 decimal places, or null when nothing is playing |
| lvl | `INFO`, `WARNING`, or `ERROR` |
| ev | event name |

When they apply, the line also has `play` (play number), `join` (`j0002`), `song` (first 8 characters of the file hash), and `title`. Anything else is under `data`. Times in `data` are seconds with 3 decimal places unless the name ends in `_clock` or `_ms`. A song position is the original file time unless the name ends in `_out`.

Example:

```json
{"v":1,"ts":"2026-11-22T06:40:01.250+05:30","run":"20261122-064001-s8","mix_t":null,"lvl":"INFO","ev":"run.start","data":{"mode":"dry-run","seed":8,"playlist":"data/output/demo.m3u"}}
```

### Event names

| ev | data fields |
|---|---|
| run.start | mode, seed, playlist |
| run.stop | reason |
| config.changed | key, old, new, source (`page`, `cli`, or `file`) |
| playlist.loaded | path, count, skipped (reasons) |
| playlist.changed | added, removed |
| song.status | song, status, seconds, and error when it failed |
| analysis.stage | song, stage, seconds, retry |
| stems.job | state (`started`, `paused`, `resumed`, `finished`), song, seconds, reason |
| plan.candidates | play, round, current song and title, candidates (top 5 with total, tempo, vibe_raw, vibe_relative, energy, key, key_confidence, penalty_pair, penalty_song, penalty_move), chosen, probability, draw_index |
| plan.window | play, song, title, window_id, entry_type, entry_point, main_start, chosen_end, reason, solo_seconds, bars |
| join.planned | play, join, song, title, move, seconds, reason, vocals |
| join.rendered | play, join, seconds, render_seconds |
| join.downgraded | from, to, reason (`quality floor`, `beat lock`, `beatless entry`, `reliable stretch`, or the join-policy reason) |
| join.started | play, join |
| join.finished | play, join, render_seconds |
| play.started | play, mix_t_start |
| play.ended | play, solo_seconds, audible_seconds |
| round.started | round, postponed |
| round.ended | round, plays, postponed |
| user.action | action (`play`, `pause`, `resume`, `continue`, `skip`, `play_next`, `stop`, `loop`, `mute`, `mood`, `seek`, `playlist`, `add_song`, `add_session_songs`, `remove_song`) and the value that action changed |
| user.rating | rating, tags, note |
| user.chat | message, reply, action, source (`keywords` or `model`), route (`auto`, `model`, or `keywords`), intent (`question`, `command`, `confirm`, or `code`), sources read, model, seconds, error |
| player.underrun | duration (how many new underruns), underruns |
| player.fallback | reason, action |
| player.lookahead | minimum and median look-ahead, in seconds, over the last interval |
| render.timing | stage or join, seconds, cache_hit |
| warn.* and error.* | message, exception, traceback, component |

`penalty_move` is false at plan time. The move is chosen after the song, so a repeated-move penalty is not known for the candidate list.

## plays.csv

One row per play. Times are file time in seconds and as `m:ss`, except `mix_t_start` and `mix_t_end`, which are master-timeline seconds.

`play, round, song, title, window_id, entry_type, entry_point, entry_point_clock, main_start, main_start_clock, planned_end, planned_end_clock, exit, exit_clock, solo_seconds, audible_seconds, bars, entry_ratio, exit_ratio, mix_t_start, mix_t_end`

`solo_seconds` is `planned_end - main_start`. `audible_seconds` is `planned_end - window_start`. `exit` is the planned end plus the join length.

## joins.csv and joins/JOIN_ID.json

`joins.csv` is one flat row. `joins/j0002.json` is the full dossier. The csv columns are:

`join_id, play_a, play_b, title_a, title_b, song_a, song_b, move, policy, tempo_mode, move_reason, length_reason, length_seconds, length_bars, tempo_ratio, beat_lock_max_ms, beat_lock_median_ms, vocals, match_quality, downgraded_from, downgrade_reason, reliable`

The dossier adds, for each song (`a` is outgoing, `b` is incoming): file start and end, section labels, local BPM, grid BPM, stretch ratio at the start, middle, and end of the overlap, whether that span is inside a reliable grid region, beat quality, vocal knowledge (`stems`, `estimate`, or `unknown`) with mean and max vocal activity, key, Camelot code, key confidence, and mean energy.

For the pair: tempo ratio, vibe raw (cosine of the embeddings) and vibe relative (the pool-normalized score), match quality, Camelot distance, and energy step. Camelot distance is the shorter number of steps around the wheel, plus one when the letter differs.

Beats are the beat times inside the overlap mapped to output milliseconds with `(beat - overlap_start) / stretch_ratio * 1000`, the first downbeat of each song in output milliseconds, and the beat-lock error (max and median, milliseconds) once the join has been measured.

Audio stats of the rendered overlap: peak, RMS, clipped sample count (absolute value at least 0.99), and bass share. Bass share is the RMS of a moving average about 200 Hz wide (a box filter of `sample_rate / 200` samples) divided by the overlap RMS. Render time is in seconds.

`mix_t_overlap`, `mix_t_takeover`, and `mix_t_exit` are master-timeline seconds. They are null until the producer places the join.

## perf.csv

One row about every 5 seconds, written by the producer:

`mix_t, look_ahead, cpu_load, memory_mb, underruns, stem_state, analysis_queue, last_join_seconds`

`cpu_load` is recent process CPU seconds divided by wall seconds. `look_ahead` and `last_join_seconds` are seconds. `memory_mb` is the working set.

## app.log

Process logging from the live set: startup, chat model calls, warnings, and other library messages. This is the same text that also appears on the console.

## chat.jsonl and chat.md

One JSON object per chat turn in `chat.jsonl`: time, listener message, DJ reply, action, source, chosen route, intent, the records read, the prompt sent to the model, model name, raw model text, seconds, and error. `chat.md` is the same conversation in readable form. The page reads this history from `/chat/history` while the set is running.

## summary.md

Written when the run ends or is stopped. It records the mode, seed, start, end, stop reason, play count, join count, and whether the writer hit an error.

## Tools

```text
python -m aidj.logs.report RUN_ID
python -m aidj.logs.pack RUN_ID
python -m aidj.logs.join RUN_ID JOIN_ID
```

`report` writes `report.md`: the timeline, every join, risky joins, fallbacks and warnings, analysis and stem jobs, and the settings snapshot. A risky join is a non-drop blend longer than 4 seconds, unknown vocals on a blend longer than 4 seconds, a beat-lock error over 10 ms, a downgraded join, or a join outside a reliable stretch.

`pack` writes `RUN_ID.zip` next to the run folder with the manifest, events, both csv files, the join dossiers, perf, chat log, process log, summary, and the report. It does not include audio.

`join` prints one dossier. When both songs are in the database and their audio is on disk, it also writes the 40 second context clip with the click overlay.
