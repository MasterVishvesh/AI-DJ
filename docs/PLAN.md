# AI Live DJ — living plan

This is the current project plan. Older files such as `docs/CURSOR_BUILD_PLAN*.md` and `docs/CURSOR_SIMPLE_PLAN_v5.md` are historical build prompts.

App: `C:\Users\Unnati computers\Desktop\Music AI Simple`  
Page (when started on 8010): `http://127.0.0.1:8010`

---

## End goal

A local AI Live DJ that:

1. Takes any playlist folder or list and plays a continuous set.
2. Understands each song: beats, key, energy, structure, vibe, and optional stems.
3. Chooses the next song and creates its own join for that pair.
4. Mixes in real time on the speakers, with a control page.
5. Can later talk with the listener (chat) and slowly learn from heard transitions, without depending only on one person's ratings.
6. Keeps analysis, decisions, and playback local. Chat, if added, only sends high-level commands.

---

## What is done

### Pipeline
- Ingest: SHA-256 song id, decode, loudness normalize, SQLite cache.
- Fast analysis: beats, key/Camelot, energy, structure/phrases, CLAP embedding.
- Feature store: `data/features.db`, embedding files, decoded WAV cache, optional stems folder. These folders belong to this project only.
- A playlist file deleted from disk is removed from the set. After it is no longer playing, its stored profile, embedding, cache, and stems are deleted.
- Background analysis queue for new or uploaded files.
- Stem queue exists. It never has to block playback. On this machine Demucs is not installed, so the stem job is off until that package is installed.

### Decision and mix
- Soft scores for tempo, vibe, key, and energy. Poor matches are mixed gently, not dropped.
- Rounds, loop, recent-pair blocking, energy arc, random seed per launch.
- Simple blend mode is the default: start near 0:00, play about 2 minutes, blend 8 bars, plain equal-power overlap.
- Classic mode and move library remain in the code.
- Beat lock through the overlap, with a safer fallback when lock is poor.
- Skip mixes at the next beat. Seek near the exit hands off to the mix.

### Live playback and UI
- Two-buffer design: producer fills a Timeline; speakers only copy prepared samples.
- FastAPI + WebSocket page: now / next / queue / health.
- Start, pause, continue, skip, stop, mute, loop.
- Seek bar and ±10 / ±20 seconds.
- Upload, remove, Play next, ratings, blend mode, energy, join length.
- Subfolder songs stay out of the automatic set. The page can add selected ones for the running session.
- Mute flushes the device buffer so silence is immediate.
- Run logs under `data/logs/`.

---

## What is pending

### Must keep the current set stable
- Install and compare Beat This! with the librosa grid. Do not switch trackers in the middle of a run.
- Finish stem coverage when Demucs is available. Until then, vocal-aware exits stay weak.
- Listening pass on another playlist, not only `data\new songe`.

### Product gaps vs the current page
- Real cover art from the file.
- Previous track.
- Live device switch without restart.
- Drag-to-reorder queue.
- True analysis percent from the backend.
- Full Help / Settings panels.

### Next AI work
- Chat panel is in: skip, pause, energy, play next, blend mode, explain, and mix comments become rating tags. Default model is local Ollama `qwen2.5:3b`. The DJ still plays when chat is missing.
- Automatic log of every heard transition with technical scores. This is the training data, not hours of manual ratings.
- Reproduce and score the annotated reel joins in `data/reference_mixes`.
- `learned_v1` stays unused until that log exists. Ratings from one listener must not be the only teacher.
- Cloud API is optional later for richer chat. It must stay out of the speaker path.

### Not the current goal
- Generating brand-new music or vocals.
- Cloud analysis in the live audio path.
- Installing FAISS, Essentia, madmom, MERT, or pedalboard unless a real listening failure appears.

---

## Tools and technologies

| Tool | Functionality | What it is doing here |
|---|---|---|
| Python 3.12 | Application language | Runs analysis, planner, mixer, API, tests |
| pydantic | Typed data models | `SongProfile`, `Play`, `MixPlan`, `DeckState` |
| NumPy | Numeric arrays | Audio samples, energy curves, cosine search |
| SciPy | Signal processing | Filters, fades, some classic mix moves |
| librosa | Music analysis | Load/fallback beats, chroma key, fallback time stretch |
| soundfile | Audio file I/O | Read/write WAV and related files |
| pyloudnorm | Loudness | Normalize songs on ingest to a target LUFS |
| ffmpeg | Decoder | Opens mp3 and m4a files |
| PyTorch CPU | Model runtime | Needed by Beat This!, CLAP, and Demucs |
| Beat This! | Beat/downbeat tracker | Preferred grid. Not installed on this machine yet |
| Demucs | Stem separation | Vocals / drums / bass / other. Not installed here yet |
| transformers | Model loader | Loads CLAP |
| CLAP `laion/clap-htsat-unfused` | Audio embedding | One vibe vector per song from three 10s windows |
| Rubber Band | Time stretch | Tempo match during a join |
| pyrubberband | Python wrapper | Calls the bundled Rubber Band executable |
| sounddevice / PortAudio | Live audio I/O | Plays the Timeline on the speakers |
| FastAPI | HTTP API | Play, pause, skip, mute, seek, upload, ratings |
| uvicorn | Web server | Serves the API and `ui/index.html` |
| websockets | Live updates | Pushes player state to the page |
| python-multipart | Uploads | Browse / Add Tracks |
| SQLite | Local database | Profiles, ratings, cached analysis |
| pytest | Tests | API, timeline, planner, live player checks |
| ruff | Linter | Style and import checks |

### Planned, not in the app yet

| Tool | Intended job |
|---|---|
| Ollama `qwen2.5:3b` | Chat control and feedback labels. No training of the mix engine |
| scikit-learn | Small later model for mix/song choice, after automatic logs exist |
| Optional cloud chat API | Richer conversation for published users who do not install Ollama |

---

## Rules that still apply

- Analysis, decide, and play stay separate.
- Heavy work runs ahead of playback.
- Cache analysis by file hash.
- BPM and key are soft scores, not hard filters.
- Stems never delay a mix.
- No cloud API in the audio path.
- Do not change working mix logic just to clean unused files.
