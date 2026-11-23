# Startup guide

Use this when the project is copied into a new folder or a new machine. Python 3.11 or newer is required. This project was built and checked on Python 3.12, Windows, CPU only.

## What to copy

Copy the code: `aidj/`, `scripts/`, `tests/`, `docs/`, `pyproject.toml`, `README.md`, `STARTUP.md`, and every `requirements*.txt`.

Leave these behind. They are large, machine-local, or generated:

| Leave behind | Why |
|---|---|
| `.venv/` | Recreate it on the new machine |
| `data/raw_tracks/` | Your music. Put the songs you want in the new folder yourself |
| `data/cache/` | Decoded audio. The pipeline rebuilds it |
| `data/stems/` | Demucs output. Reused if you copy it, otherwise rebuilt |
| `data/embeddings/` | CLAP index. Rebuilt by the pipeline |
| `data/features.db` and `data/output/` | Analysis database, renders, and ratings |
| `tools/rubberband/` | GPL binaries. Download them again. Do not commit them |

`data/output/` holds the listening wavs, the context and full-chain files, and `transition_log.csv`. Copy that folder only when you want the same listening files on the new machine.

## 1. Python environment

From the project folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`requirements.txt` is the Step 0 set: numpy, scipy, librosa, soundfile, pyloudnorm, pydantic. `requirements-dev.txt` adds pytest and ruff. The pins match the environment that was checked.

Confirm the base install:

```powershell
python -m pytest -m "not slow" -q
python -m ruff check .
```

## 2. ffmpeg

Needed from Step 1 to open mp3 and m4a files.

```powershell
winget install Gyan.FFmpeg
```

Open a new terminal after installing so `ffmpeg` is on PATH. macOS: `brew install ffmpeg`. Linux: `sudo apt install ffmpeg`.

## 3. Beats (Step 2)

There is no NVIDIA GPU in the setup this project was built on, so PyTorch stays on the CPU index. Install that build first. A later install must not replace it with a CUDA build.

```powershell
python -m pip install torch==2.15.0+cpu torchaudio==2.11.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-beats.txt
```

`requirements-beats.txt` pins `torch==2.15.0+cpu`, `torchaudio==2.11.1+cpu`, and `beat-this==1.1.0`.

## 4. Stems (Step 5)

```powershell
python -m pip install -r requirements-stems.txt --upgrade-strategy only-if-needed
```

That pins `demucs==4.1.0`. The first real separation downloads the `htdemucs` weights. Demucs runs with 2 threads. Songs that already have a finished stem folder are not separated again.

## 5. Embeddings (Step 6)

```powershell
python -m pip install -r requirements-embeddings.txt --upgrade-strategy only-if-needed
```

That pins `transformers==5.23.0`. The first analysis downloads `laion/clap-htsat-unfused`. Machines without those weights fall back to averaged MFCC and chroma.

## 6. Tempo change (Step 7)

```powershell
python -m pip install -r requirements-audio.txt
```

That pins `pyrubberband==0.4.0`. The Rubber Band executable is separate. On Windows, unzip the GPL build from [the 4.0.0 Windows CLI zip](https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip) into `tools/rubberband`. The code finds `tools/rubberband/**/rubberband.exe` even when `rubberband` is not on PATH. Rubber Band is GPL, with a separate paid commercial license. This is fine for a personal project. Do not commit the binaries.

macOS: `brew install rubberband`. Linux: `sudo apt install rubberband-cli`.

## 7. Check the environment

```powershell
python scripts/check_env.py
```

You want `torch`, `beat_this`, `demucs`, `transformers`, and `pyrubberband` available, `ffmpeg` on PATH, and a bundled `rubberband.exe`. `madmom`, `essentia`, `faiss`, `pedalboard`, `sounddevice`, `fastapi`, and `uvicorn` stay missing until a later step needs them.

## 8. Analyze songs and render a transition

Put songs in `data/raw_tracks/`. The fast tier (beats, key, energy, structure, embedding) does not wait for Demucs:

```powershell
python -m aidj.pipeline analyze "data\raw_tracks" --no-stems
```

Once a song has an embedding, a later run reuses it and skips stems. To separate one song and store the stems on its profile, run that file with `--force` before you rely on vocal-aware mixes:

```powershell
python -m aidj.pipeline analyze "data\raw_tracks\your-song.mp3" --force
```

`python -m aidj.analyzer.stems` separates one file and prints the stem paths. It does not write the database. A finished stem folder is reused, so Demucs does not run again.

`scripts/demo_transition.py` renders an overlap for songs in a folder. `scripts/render_context.py` and `scripts/rate_transitions.py` are wired to six named pairs (SOLID BODY, UDI UDI, Hero Honda, Fortuner, Gori Nache, 52 GAJ, Abhi Toh Party). They need those files under `data/raw_tracks`. The context script writes a 30-second wav and a full-chain flac per pair into `data/output/`. Add `--ticks` to mark the overlap. The rating script asks for a score from 1 to 5. `--seed` stores the notes already collected.

## Layout

```text
aidj/          library (analysis, decision, engine, store)
scripts/       checks, the demo render, context renders, the rating tool
tests/         pytest
data/          raw tracks, cache, stems, embeddings, features.db, output
tools/         rubberband binaries, not committed
```

Paths come from `aidj/config.py`. Nothing in the library hard-codes this machine.

## What is not installed yet

`api` and `learning` in `pyproject.toml` are empty. Live playback (`sounddevice`), the API (`fastapi`, `uvicorn`), and the small learning model are later steps. Do not install them until that step starts.
