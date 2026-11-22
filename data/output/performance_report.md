# Performance report

Measured on this PC (CPU only), Python 3.12, sample rate 44,100 Hz, no downsampling. Seed 1. Playlist `data/raw_tracks`.

The mix is computed in mono, which is the playback path. The dry-run file is stereo: the same mono mix copied to both channels, PCM 16-bit. The live null file is the mono master the clock pulled. Speakers copy that master to both channels.

The 3× line and the 10-second look-ahead line were both clear, so none of the later optimizations were applied.

## 1. Offline dry run

Command:

```powershell
python -m aidj.session.dryrun --playlist "data\raw_tracks" --minutes 20 --seed 1 --out "data\output\dryrun_20min.wav"
```

| Item | Value |
|---|---|
| File | `data/output/dryrun_20min.wav` |
| Set log | `data/output/set_log.csv` |
| Format | 44,100 Hz, 2 channels, PCM_16 |
| Plays | 15, all in round 1 |
| Planned windows | 21.42 min (the planner stops on the first play that carries the sum past 20 min) |
| Rendered audio | 18.53 min (1,111.86 s). Each 10–15 s overlap is stored once, so the file is shorter than the sum of the windows |
| Wall time | 1.14 min (68.4 s) |
| Parent process CPU | 0.26 min (15.6 s) |
| Render speed | **16.28× real time** (minutes of music per minute of wall clock) |
| Music per parent-CPU minute | 71×. Rubber Band runs as `rubberband.exe`, so its CPU is not inside the parent counter. The wall-clock speed above is the one compared with 3× |
| Beat-matched joins | 64% |
| Peak memory | 1,179.6 MB |
| Final memory | 709.7 MB |

### Stage times

Stage times are wall-clock seconds inside the render. “Music per minute of this stage” is the 18.53 minutes of audio divided by that stage’s minutes.

| Stage | Seconds | Share of measured time | Music per minute of this stage |
|---|---:|---:|---:|
| Decode or cache read | 14.57 | 22% | 76× |
| Time-stretch | 45.95 | 69% | 24× |
| Filters and effects | 1.58 | 2% | 704× |
| Mixing | 0.42 | 1% | 2,650× |
| Writing the stereo file | 4.17 | 6% | 267× |
| Stages combined | 66.69 | | 16.7× |

Time-stretch is the largest stage and is still 24× real time on its own. Decode reads the loudness-normalized cache wav through librosa. The overlap is the only audio that is stretched. The rest of each window is copied.

### Five slowest plays

| Song | CPU (wall) | Music | Decode | Stretch | Filters | Mix |
|---|---:|---:|---:|---:|---:|---:|
| Dhai Litre Dudh Gelya 12 Tikkad Khau Su | 8.81 s | 87.1 s | 0.68 s | 7.97 s | 0.14 s | 0.02 s |
| Hookah Bar Lyrics - Khiladi 786 | 7.87 s | 84.4 s | 1.15 s | 6.58 s | 0.12 s | 0.01 s |
| song7 Gori Nache | 7.73 s | 90.4 s | 1.39 s | 6.23 s | 0.08 s | 0.01 s |
| Laal Peeli Akhiyaan | 7.60 s | 83.1 s | 0.86 s | 6.62 s | 0.10 s | 0.01 s |
| Lamba Lamba Ghunghat | 7.35 s | 90.0 s | 0.91 s | 6.29 s | 0.13 s | 0.01 s |

## 2. Live null output, real time

Command:

```powershell
python -m aidj.live.player --playlist "data\raw_tracks" --seed 1 --null-output "data\output\live_20min.wav" --seconds 1200
```

The background analysis queue was on. The pull follows the wall clock. If the buffer is late, the block is silence and counts as an underrun. It does not pause the clock to hide the gap.

About one minute in, two files that were not in the library were copied into `data\raw_tracks`:

- `Daru Badnaam.mp3` (from `data/reference_mixes`)
- `TENNU LE.mp3` (from `data/reference_mixes`)

The watcher saw both. Fast-tier analysis finished in 122 s and 68 s. Each one was placed as the next song and then mixed in. The copies were removed from the playlist folder after the run. Their profiles remain in the database as `ready_fast`.

| Item | Value |
|---|---|
| File | `data/output/live_20min.wav` |
| Format | 44,100 Hz, mono master, PCM_16, 1,200.00 s |
| Wall time of the clocked pull | 1,205.8 s |
| Parent process CPU | 593.9 s |
| CPU load | 0.49 (parent CPU seconds / wall seconds, including both analyses). 1.0 would be one core busy the whole time |
| Underruns | 0 |
| Fallback events | 0 |
| Look-ahead minimum | **22.90 s** |
| Look-ahead median | 65.91 s |
| Longest silence | 0.001 s |
| Longest silence outside a 100–200 ms dip | 0.001 s |
| Silences longer than 250 ms | 0 |

Warnings recorded on the page were only the two “analyzing …” lines for the songs added during the run.

## 3. Optimization

Not run. The rule was to change the renderer only if the dry run was under 3× real time or the live look-ahead fell under 10 s.

- Dry-run speed was 16.28×.
- Live look-ahead minimum was 22.90 s.

The five steps (memory-mapped decode cache, stretching only the played window, a separate render process, cheaper effects, a faster Rubber Band engine outside the overlap) were left as they are. Stretching already covers only the overlap, not the whole file.

## 4. Tests

`python -m pytest -m "not slow"` — 109 passed, 1 deselected, 3 existing librosa warnings.

## 5. Continuous tempo curve

The same 20-minute command was run again after each play got one tempo curve. The entry ratio now holds through the overlap, eases to 1.0 over up to 8 bars, and eases to the exit ratio before the next overlap. A ratio within 1.5% of 1.0 stays at 1.0. The middle of the window is still copied.

| Item | First run | This run |
|---|---:|---:|
| Rendered audio | 18.53 min | 18.57 min |
| Wall time | 1.14 min | 0.37 min |
| Render speed | 16.28× | 49.89× |
| Decode or cache read | 14.57 s | 6.81 s |
| Time-stretch | 45.95 s | 13.18 s |
| Filters and effects | 1.58 s | 0.44 s |
| Mixing | 0.42 s | 0.10 s |
| Writing | 4.17 s | 1.46 s |
| Peak memory | 1,179.6 MB | 1,179.5 MB |
| Final memory | 709.7 MB | 710.7 MB |

The cache and Rubber Band were already warm, so this run is not a like-for-like cost of the extra glides. Stretch is still the slow stage, and it now includes those glides. The largest beat-to-beat change in `set_log.csv` is 0.143% per beat. The limit is 0.5%.

`python -m pytest -m "not slow"` — 117 passed, 1 deselected, 3 existing librosa warnings.
