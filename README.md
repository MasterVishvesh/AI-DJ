# AI Live DJ

This copy plays in **simple blend** mode. Each new song starts at the beginning of the file (or a few seconds later when `data/start_offsets.csv` says so). The song that is playing keeps going for about two minutes, until its line can finish, then the next song blends in for 4 bars when both beat grids are trustworthy, or for 2 bars with a low-pass fade when they are not. Drop, echo, buildup, and the long crossfade stay in the code. `--classic` turns simple mode off.

The app plays a playlist as a continuous DJ set. It analyzes each song, chooses the next song and the join, and mixes them on the speakers while a page shows what is playing. Analysis, the mix decision, and playback stay in separate layers. A round plays every ready song once, then the next round uses a different order. The set keeps going until you stop it.

Steps 0 to 11 are in place, plus the listening fixes that followed: the first song of a launch starts at 0:00, the incoming song enters before its takeover, joins default to 10–15 seconds (or each move’s own length), skip mixes at the next beat instead of dropping the buffer, beat grids are locked through the overlap, and stems run in the background.

Requires Python 3.11 or newer. This machine uses Python 3.12.

## Setup

From this folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements.txt` pins the runtime packages. `requirements-dev.txt` adds pytest and ruff. `pyproject.toml` is the project definition. Optional groups are installed only in their own step. `beats`, `stems`, `embeddings`, and `audio` are filled. `api` and `learning` stay empty until then.

To install this folder as a package after the files exist:

```powershell
python -m pip install -e ".[dev]"
```

## System tools

These are not pip packages.

| Tool | Needed | Windows | macOS | Linux |
|---|---|---|---|---|
| ffmpeg | Step 1, to open mp3 and m4a | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |
| rubberband | Step 7, tempo change | Unzip the [Windows CLI](https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip) into `tools/rubberband`. GPL for this personal project; a paid license is separate. Do not commit the binaries. `scripts/check_env.py` reports this folder even when `rubberband` is not on PATH. | `brew install rubberband` | `sudo apt install rubberband-cli` |

Both can stay missing until the step that uses them. `python scripts/check_env.py` reports what is present.

## Step 1 choices

The song id is the SHA-256 of the file bytes, so the same recording always maps to one database row. Deck gains are a map of control name to linear gain. Active effects are a list of effect names. Those two fields are filled in when playback exists.

## Step 2 choices

Beat tracking tries Beat This! first and falls back to librosa. There is no NVIDIA GPU here, so PyTorch is the CPU build. The main BPM is folded into 70–180. Half-time and double-time stay in the candidate list at lower confidence. Downbeats from librosa assume 4/4.

```powershell
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install beat-this
```

## Step 3 choices

Key detection uses librosa chroma-CQT and the Krumhansl-Schmuckler profiles. No Essentia. Camelot distance is a soft score: 1.0 for the same code, 0.8 for a neighbor on the wheel or the relative major/minor, then 0.15 less for each further step. The energy curve is full-band RMS, about one value per second, scaled to 0–1. A bass curve below 200 Hz is computed the same way but is not stored yet, because `SongProfile` has no field for it.

## Step 4 choices

Phrase boundaries are every 8th downbeat from the first downbeat. Sixteen-bar and 32-bar phrases land on that grid. Sections come from beat-synchronous chroma and loudness, checked with a self-similarity matrix. If that split looks weak, the song is cut into 16-bar blocks instead. The first section is called intro and the last outro. Middle sections are verse, build, or drop from the energy curve, and those names are approximate. A mix-in is the earliest reliable phrase, including the intro when that intro is on the grid. A mix-out is the latest reliable bar that still leaves at least 8 bars behind it. If the stretch between them is under half the song, both points move to the intro and the end and the transition is not beatmatched.

## Step 5 choices

Stem separation uses Demucs `htdemucs` and writes vocals, drums, bass, and other under `data/stems/<song id>/`. The full music without vocals is `instrumental.wav`, mixed from drums, bass, and other. There is no NVIDIA GPU here, so it runs on the CPU, with one pass and no extra time shifts. A requested time window is saved in its own folder so it does not replace a full-song split. Vocal activity is the vocal RMS about twice a second, scaled to 0–1. A stretch counts as vocals when any value in it is at least 0.2.

## Step 6 choices

The vibe of a song is a CLAP embedding from `laion/clap-htsat-unfused`. Three 10-second windows, from the start, middle, and end, are averaged into one vector. Similarity search is a NumPy cosine comparison, saved under `data/embeddings/`. FAISS is not installed. Tests and machines without the CLAP weights use averaged MFCC and chroma instead. MERT is not used.

```powershell
python -m pip install transformers==5.23.0 --upgrade-strategy only-if-needed
python -m aidj.pipeline analyze "data\raw_tracks\New folder" --no-stems
python scripts\check_embeddings.py "data\raw_tracks\New folder"
```

## Step 7 choices

Tempo change uses Rubber Band. On Windows the executable lives under `tools/rubberband` (unzip the GPL build from the link in the table above; do not commit it). It does not have to be on PATH. librosa's time stretch is the fallback when that executable is missing. The stored tempo ratio is the incoming tempo divided by the outgoing tempo after half-time or double-time is chosen, whichever stretch is closest to none. A beat-matched overlap meets in the middle, at most 6 percent each side, then glides back. EQ and the bass swap are SciPy filters. Pedalboard is not installed.

```powershell
python -m pip install pyrubberband
```

## Run

From this folder, with the virtual environment active:

```powershell
.\.venv\Scripts\python.exe -m aidj.app --playlist "data\demo.m3u"
```

Skip talk at the start of one song, then the queue shows `starts at 0:05`:

```powershell
.\.venv\Scripts\python.exe scripts\set_start_offset.py "song name" 5
```

That starts the speakers and opens `http://127.0.0.1:8000`. `--seed 8` rebuilds the same set. `--join-policy by_move` gives each move its own length; the default `fixed_10_15` keeps joins at 10–15 seconds. `--port` changes the page. `--no-browser` leaves the page closed. `--device` picks a sound card.

A plan with no audio, four rounds, written to a set log:

```powershell
.\.venv\Scripts\python.exe -m aidj.session.dryrun --playlist "data\raw_tracks" --plan-only --rounds 4 --seed 1
.\.venv\Scripts\python.exe scripts\compare_rounds.py data\output\set_log.csv
```

## Playlist formats

`--playlist` accepts three kinds of list:

- A folder. Audio files underneath it are included. Helper files such as beat-check wavs are ignored.
- An `.m3u` or `.m3u8` file.
- A `.txt` file with one path per line.

Missing files are skipped and logged. The same recording, and songs already marked as near-duplicates, appear once. Names with Devanagari and full-width characters are read as UTF-8. Dropping a new file into the folder while the set is playing queues it; it joins after the fast analysis finishes.

## Controls

On the page: Play, Pause, Skip, Stop, and Loop. Skip mixes the already planned next song at the next beat, at most 4 seconds away, and a second skip during a join waits until that join finishes. The energy slider pushes the next songs calmer or higher. Play next, on a song in the queue, mixes that song in with the same kind of join. Save rating stores 1–5 and the selected tags for the last transition. A change of join length waits for the next planned join.

The keyboard in the player window uses the same actions: `p` pause, `n` skip, `s` stop, `l` loop, `1`–`5` rate, `q` quit.

## Settings

`join_policy` is `fixed_10_15` or `by_move`. The page buttons and `--join-policy` set it. `seed` is the planner seed (`--seed`). Stems are optional and never block playback: a two-worker queue separates songs that do not have stems yet, writes FLAC, and pauses when rendering falls under 3× realtime or the buffer drops under 5 seconds. The page shows `stems N of M`. A stereo vocal estimate is stored only when its F1 against real stems is at least 0.7. On this library the macro F1 is 0.55, so songs without stems get no vocal handling.

Other defaults live in `aidj/config.py`: overlap, glide, move lengths, and the energy step that can shorten a long blend when `by_move` is on.

## Pending work

- Install Beat This! and compare its beat grid with the librosa grid on this playlist. The current analysis uses librosa because Beat This! is not installed. Look at this after the playlist analysis and a listening pass. Do not switch trackers in the middle of a run.

## Known limits

This PC is CPU only (no NVIDIA GPU), so Demucs takes about 4–5 minutes a song and the remaining stem job is several hours. Key detection is a weak hint, not a gate. Beat tracking still slips on some regional tracks, intros, and breakdowns. Windows are about a minute, not the whole file. The same song can return in a later round with a different window. Rubber Band is optional; without it, time stretch falls back to librosa. The vocal estimate is not used until it clears the F1 gate.

## Checks

```powershell
python -m pytest
python -m ruff check .
python scripts/check_env.py
```
