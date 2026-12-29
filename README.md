# AI Live DJ

Local app that turns a playlist into a continuous DJ set. It analyzes songs, chooses the next song and the join, mixes on the speakers, and shows a control page.

Core analysis, decisions, and playback stay on this machine. No cloud API is used in the audio path.

Requires Python 3.11 or newer. This machine uses Python 3.12, Windows, CPU only.

## What the app does now

- Default mode is **simple blend**. `--classic` or the page blend-mode switch uses the older multi-move planner.
- Each new song starts at the beginning of the file, or a few seconds later when `data/start_offsets.csv` says so.
- The current song plays from about **2 minutes** (`simple_search_start = 120s`, with a small jitter). After the first hook or chorus, the planner looks for a finished line: a vocal gap when stems exist, otherwise a section end, drum-and-bass drop, or 8-bar phrase. Hard cap is **200 seconds**.
- The next song blends in over **8 bars**. Tempos within 8% can be stretched toward each other. Farther tempos still overlap. The live simple path uses a plain equal-power fade.
- Classic mode can use low-cut bass swap, filter sweep, echo cut, buildup drop, and long crossfade.
- A round plays every ready song once, then the next round uses a different order. Loop stays on until you stop it.
- Each launch picks a **random planner seed** unless you pass `--seed N`. The page shows that seed under System health.
- Skip mixes the planned next song at the next beat. Seek (`±10s`, `±20s`, or drag the progress bar) jumps inside the current window. Near the exit, seek hands off to the normal mix.
- Mute silences the speakers immediately and flushes the device buffer. The set keeps advancing. Stop fades out; Continue / Start resumes.
- Upload, remove, Play next, energy slider, join length, ratings, and live WebSocket updates are on the page.
- **Add Songs** opens a system file dialog. Songs from any folder join the running session where they are stored and mix the same way as other added songs.
- **Load Playlist** opens a system dialog for a folder or a playlist file and replaces the queue. The song already playing finishes, then the set continues from the new playlist.
- **Chat** on the page talks to a local Ollama model (`qwen2.5:3b` by default). It can skip, pause, change energy, play a named song next, explain the current choice, and turn a mix comment into a rating. The set still plays if Ollama is closed.
- If a song file is deleted from the playlist folder, the player drops that song. A song that is playing mixes to the next song, then its database row, embedding, cache, and stems are removed. The page Remove button only takes the song out of the current set.

## Setup

From this folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements.txt` pins the base audio and API packages. Optional groups live in `requirements-beats.txt`, `requirements-stems.txt`, `requirements-embeddings.txt`, and `requirements-audio.txt`. `learning` in `pyproject.toml` stays empty.

To install this folder as a package:

```powershell
python -m pip install -e ".[dev]"
```

## System tools

These are not pip packages.

| Tool | Needed for | Windows |
|---|---|---|
| ffmpeg | Decode mp3 and m4a | `winget install Gyan.FFmpeg` |
| rubberband | Tempo stretch | Unzip the [Windows CLI](https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip) into `tools/rubberband`. Do not commit the binaries. |

`python scripts/check_env.py` reports what is present. If Rubber Band is missing, time stretch falls back to librosa. On this machine Beat This! and Demucs are not installed, so beats use librosa and stem jobs stay off or paused until Demucs is installed.

## Run

From this folder, with the virtual environment active:

```powershell
.\.venv\Scripts\python.exe -m aidj.app --playlist "data\new songe" --port 8010
```

`--playlist` also accepts a folder, `.m3u` / `.m3u8`, or a `.txt` list. `--seed 8` rebuilds the same set. `--classic` starts in classic mode. `--join-policy by_move` is the default; `fixed_10_15` keeps joins at 10–15 seconds. `--no-browser` leaves the page closed. `--device` picks a sound card. `--no-stems` turns the stem job off.

The page opens at `http://127.0.0.1:8010` when that port is used. The app default port is `8000` if `--port` is omitted.

Skip talk at the start of one song:

```powershell
.\.venv\Scripts\python.exe scripts\set_start_offset.py "song name" 5
```

A plan with no audio:

```powershell
.\.venv\Scripts\python.exe -m aidj.session.dryrun --playlist "data\raw_tracks" --plan-only --rounds 4 --seed 1
```

## Playlist formats

- A folder. Only the audio files sitting in that folder start the set. Songs in subfolders or anywhere else can join this session with **Add Songs**.
- An `.m3u` or `.m3u8` file.
- A `.txt` file with one path per line.

Missing files are skipped and logged. The same recording appears once. Names with Devanagari and full-width characters are read as UTF-8. Dropping a new file into the folder, or uploading from the page, queues analysis. The song can mix after the fast tier finishes.

## Page controls

- **Start / Pause / Continue**, Skip, Stop, Mute, Loop
- Progress bar drag, `±10s`, `±20s`
- Blend mode: Simple blends / Classic moves
- Join length: 10–15s / By move
- Set energy slider
- Queue search, filters, Add Tracks, Add Songs, Load Playlist, Play next, remove
- Chat: skip, energy, play next, explain, and mix feedback
- Last mix: stars, tags, note, Save rating
- System health: look-ahead, CPU, stems, last join, set seed

Keyboard in the player window: `p` pause, `n` skip, `s` stop, `m` mute, `l` loop, `1`–`5` rate, `q` quit.

## How a song profile is built

The song id is the SHA-256 of the file bytes. The same recording always maps to one database row in `data/features.db`.

Fast tier, enough to mix:

1. Decode and loudness-normalize
2. Beats, downbeats, tempo candidates
3. Key and Camelot code
4. Energy curve
5. Sections and phrases
6. CLAP vibe embedding (MFCC fallback if CLAP weights are missing)

Stems run later in the background and must never delay a mix.

## Tools used to build this

| Tool | What it does in this app |
|---|---|
| Python 3.11+ | Whole app |
| pydantic | Typed song profiles, plays, and mix plans |
| NumPy / SciPy | Arrays, filters, cosine similarity, fades |
| librosa / soundfile | Load audio, fallback beats, key chroma, time stretch fallback |
| pyloudnorm | Loudness normalize on ingest |
| ffmpeg | Decode mp3 / m4a |
| PyTorch CPU + Beat This! | Preferred beat tracker when installed |
| Demucs | Optional stem split: vocals, drums, bass, other |
| transformers + CLAP | Vibe embedding from start / middle / end windows |
| Rubber Band / pyrubberband | Tempo change during a mix |
| sounddevice | Live speaker playback |
| FastAPI / uvicorn / websockets | Control API and live page updates |
| Ollama + `qwen2.5:3b` | Optional local chat. Maps talk onto existing controls |
| SQLite | Song profiles, ratings, play windows |
| pytest / ruff | Tests and lint |

Not used unless a later need appears: Essentia, madmom, FAISS, pedalboard, MERT, Redis, PostgreSQL, SQLAlchemy.

## Project files

| Path | Role |
|---|---|
| `aidj/` | Analysis, planner, mixer, live player, API |
| `ui/index.html` | Control page |
| `data/` | Music, cache, stems, embeddings, logs, database |
| `docs/PLAN.md` | End goal, done work, pending work, tools |
| `docs/UI_NOW_AND_NEXT.md` | Page layout notes |
| `tests/` | Pytest suite |
| `scripts/` | Env checks, offsets, reports, listening helpers |

Older `docs/CURSOR_*.md` files are historical build prompts. The living plan is `docs/PLAN.md`.

## Known limits

- This PC is CPU only. Demucs, when installed, is slow.
- Beat This! is the preferred tracker, but it is not installed here, so analysis currently uses librosa. Beat tracking still slips on some regional tracks, intros, and breakdowns.
- Key detection is a soft score, not a hard gate.
- Previous-track is disabled. Device switching still needs a restart. Cover art is generated, not read from the file. Queue drag-reorder is not built yet.
- The learned decision engine (`learned_v1`) is a stub. The live planner still uses soft rules.
- Chat needs Ollama for free-form sentences. Short commands such as skip still work without it.
- Mix-choice learning from ratings and reel joins is not trained yet.

## Checks

```powershell
python -m pytest
python -m ruff check .
python scripts/check_env.py
```
