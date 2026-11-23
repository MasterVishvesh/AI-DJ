# AI Live DJ: Cursor Build Plan (v3)

**Status:** Steps 0 to 6C are done. Next: Step 6D, then Step 7. Use ONLY this file; ignore any older version of the plan.

Workspace folder: `music Ai`
Reference document: `AI_Live_DJ_Architecture.docx` (or PDF) in the same folder. Read it when a step needs more detail.

## How to use this file

1. Put this file and the architecture document in the `music Ai` folder.
2. Copy **Part A** into `.cursor/rules/project.mdc` (or `AGENTS.md`) so Cursor remembers it for every step.
3. Run the steps in **Part B** **one at a time**, in order. Paste one step as a prompt, let Cursor build it, run the acceptance check, fix problems, commit to git, then move on.
4. Do not paste two steps together. Each step depends on the one before it.
5. **Lean rule:** each step says exactly what to install. Install only that, nothing earlier and nothing later. Alternatives (madmom, Essentia, MERT, FAISS, pedalboard) are NOT installed unless the test for the starting option fails.

---

# PART A: Project Rules (paste into `.cursor/rules/project.mdc`)

## Project

Build an **AI Live DJ** in **Python 3.11+**. It plays music continuously and mixes songs like a skilled DJ, for **any song** (not a fixed playlist). The C++ audio core comes much later, so keep the design clean enough to be replaced behind the same interfaces.

## Architecture (six layers)

1. **Ingestion**: decode audio, normalize loudness, fingerprint the file, register it.
2. **Analysis**: beats, downbeats, tempo candidates, key and Camelot code, sections and phrases, energy curve, stems (Demucs), vocal activity, vibe embedding (MERT or CLAP).
3. **Feature store**: SQLite for Song Profiles, FAISS for embeddings, file cache for decoded audio and stems.
4. **Decision Engine (pluggable)**: takes the current song profile and candidates, returns a `MixPlan`. Starts as simple rules (`rules_v0`). Must be replaceable by a learned model later without touching other layers.
5. **Audio engine**: two virtual decks, tempo matching, phase alignment, mixer (gain, EQ, filters, effects), scheduler that executes a `MixPlan`.
6. **API + UI + feedback**: FastAPI and WebSocket, simple web UI, feedback logging.

## Design principles (always follow)

- Separate **understanding** (analysis), **deciding** (decision engine) and **playing** (audio engine). They talk only through typed data objects (`SongProfile`, `MixPlan`, `DeckState`).
- Heavy work (analysis, stems, embeddings) runs **ahead of playback in the background**. The real-time audio path never reads from disk, runs model inference or allocates large memory.
- **Cache everything**: analyze each song once, keyed by file hash.
- Rules like BPM and key compatibility are **soft scores, not hard filters**, so cross-genre mixes (for example Haryanvi to English) stay possible.
- Store several **tempo candidates with confidence** (half-time and double-time matter), not only one BPM.
- **Two analysis tiers (the PC is CPU-only, Demucs is slower than the song length).** Fast tier = ingest, beats, key, energy, structure, embedding (no stems); a song is mixable as soon as the fast tier finishes. Stem tier = Demucs, run in the background at low priority (or only on the transition windows), and used to upgrade a mix only if ready in time. Nothing may ever wait for stems.
- **Trust the refined beat grid, not the display BPM.** The tracker's beat times sit on a 20 ms grid, so the old BPM is a rounded guess (for example SOLID BODY showed 125.00 but the fitted grid is 126.988). Tempo matching and beat alignment use `grid_bpm`, `grid_offset` and the local tempo inside the transition window. The tracker is least reliable in intros, breakdowns, fills and endings, which is where mixes happen, so beat-matching is only done inside `grid_reliable_regions`. Where a window is not reliable, use a non-beatmatched transition (echo-out, filter sweep, or a cut on a bar line).
- Core analysis and mixing run **locally**. No cloud API in the audio path. An LLM API may be added later for optional text-only advice, never for live audio.

## Lean install policy (IMPORTANT, always follow)

- **Start with ONE option per component.** Build it, test it on real songs, and only if the result is not good enough, switch to the next option in the table below. Do not build or install alternatives in advance.
- **Install only the packages the current step needs.** Never install packages for a later step. Never add a dependency that is not listed for the current step. Keep the environment and codebase small.
- Declare optional dependency groups in `pyproject.toml` if useful, but do **not** install them until their step.
- Every option sits behind a small interface (for example `BeatBackend`, `EmbeddingBackend`) so a later switch is one new file plus one config change.
- A fallback is allowed only if it uses packages that are already installed (for example librosa). Do not install extra packages just to have a backup.
- Use the **CPU build of PyTorch** unless the machine has an NVIDIA GPU. Model weights download on first use, not at install time.
- If a library is painful to install, stop and tell me; do not spend time fighting it.

## Tech stack (final starting choices)

| Component | Start with | Switch to ONLY if my test fails | Installed at |
|---|---|---|---|
| Language and data | Python 3.11+, `pydantic`, type hints | none | Step 0 |
| Audio loading, loudness | `librosa`, `soundfile`, `pyloudnorm`, `numpy`, `scipy` | none | Step 0 |
| Database | Python built-in `sqlite3` | SQLAlchemy | Step 1 (nothing to install) |
| Beats and downbeats | **Beat This!** (needs CPU `torch`) | librosa (already installed), then madmom | Step 2 |
| Key detection | **librosa chroma + Krumhansl-Schmuckler** | Essentia | Step 3 (nothing to install) |
| Energy, structure | librosa, numpy, scipy | none | Steps 3 to 4 (nothing to install) |
| Stems | **Demucs** | none | Step 5 |
| Embeddings | **CLAP** via Hugging Face `transformers` | MERT | Step 6 |
| Similarity search | **NumPy brute-force cosine search** | FAISS | Step 6 (nothing to install) |
| Tempo change | **pyrubberband** (needs the rubberband tool) | librosa time stretch | Step 7 |
| EQ, filters, echo | **SciPy and NumPy** | pedalboard | Step 7 (nothing to install) |
| Decision brain | simple rules (`rules_v0`) | small scikit-learn model | Step 8, scikit-learn at Step 11 |
| Live playback | `sounddevice` | none | Step 9 |
| API | FastAPI, `uvicorn` | none | Step 10 |

Not used unless a real need appears: LightGBM, MLflow, Redis, PostgreSQL, SQLAlchemy, FAISS, pedalboard, Essentia, madmom, MERT.

## How we decide an option works (checkpoints)

I will test with 8 to 10 of my own real songs (Haryanvi, Punjabi, Bollywood, English). Suggested starting checks:

- **Beats and downbeats:** a click track overlaid on the song should sit on the beat; BPM not half or double; the first click of each bar matches the real bar start. Target: at least 8 of 10 songs correct.
- **Key:** exact or neighbouring Camelot code on about 6 of 10 songs (key is only a soft score).
- **Embeddings:** the 3 nearest neighbours of each song should mostly make musical sense. If they look random, switch to MERT.
- **Transitions:** beats stay locked through the overlap, no doubled bass, no clipping.

If a checkpoint fails, report the failure to me and propose the next option from the table. Do not switch on your own.

## Folder structure

```
music Ai/
├── CURSOR_BUILD_PLAN.md
├── docs/                    # architecture document
├── data/
│   ├── raw_tracks/          # input music (git-ignored)
│   ├── cache/               # decoded audio (git-ignored)
│   ├── stems/               # Demucs output (git-ignored)
│   └── features.db          # SQLite + faiss index files
├── aidj/
│   ├── config.py
│   ├── schemas.py           # SongProfile, MixPlan, DeckState (pydantic)
│   ├── ingest/loader.py
│   ├── analyzer/
│   │   ├── beat_tracker.py
│   │   ├── key_detector.py
│   │   ├── energy.py
│   │   ├── structure.py
│   │   ├── stems.py
│   │   └── embeddings.py
│   ├── store/
│   │   ├── database.py
│   │   └── vector_index.py
│   ├── pipeline.py          # analyze_song(path) -> SongProfile
│   ├── decision/
│   │   ├── interface.py     # DecisionEngine protocol
│   │   ├── rules_v0.py
│   │   └── learned_v1.py    # placeholder for later
│   ├── engine/
│   │   ├── deck.py
│   │   ├── time_stretch.py
│   │   ├── mixer.py
│   │   ├── scheduler.py
│   │   └── offline_render.py
│   ├── live/runner.py       # look-ahead live loop
│   └── api/server.py
├── ui/
├── training/
├── tests/
├── pyproject.toml
└── README.md
```

## Coding rules

- Every function has type hints and a short docstring.
- Keep modules small and single-purpose. No circular imports between layers. `decision` must not import from `engine`, and `engine` must not import from `analyzer`; both depend only on `schemas`.
- Never hard-code absolute paths; use `config.py`.
- Write a test for every step. The step is **not done** until its acceptance check passes.
- Log with the `logging` module, no bare `print` in library code.
- Do not add features that belong to a later step. If something is unclear, make the simplest reasonable choice and note it in the README.

---

# PART B: Step-by-step prompts

---

## STEP 0: Project setup

```
Set up the Python project for the "AI Live DJ" described in the project rules.

Do this:
1. Create the folder structure from the rules (empty packages with __init__.py, empty placeholder files where needed).
2. Create pyproject.toml (Python >=3.11). Required dependencies ONLY: numpy, scipy, librosa, soundfile, pyloudnorm, pydantic. Dev group: pytest, ruff. Declare optional groups (beats, stems, embeddings, audio, api, learning) as empty placeholders to be filled in their own steps. Install ONLY the core and dev packages now. Do NOT install torch, transformers, demucs, faiss, pedalboard, sqlalchemy, fastapi or anything else.
3. Create aidj/config.py with a Settings class (pydantic-settings or dataclass) holding: data paths, target sample rate 44100, target loudness -14 LUFS, cache dir, database path, stems dir.
4. Create .gitignore (data/raw_tracks, data/cache, data/stems, *.db, .venv, __pycache__, .env).
5. Create a README.md with setup instructions (venv, install, ffmpeg and rubberband system requirements for Windows/macOS/Linux).
6. Add a tests/test_smoke.py that imports the package.
7. Add a scripts/check_env.py that prints which optional dependencies and system tools (ffmpeg, rubberband) are available.

Acceptance: `pytest` passes, `ruff check .` passes, and `python scripts/check_env.py` runs and reports missing tools clearly.
Do NOT implement any audio logic yet.
```

---

## STEP 1: Data contracts and ingestion

```
Implement the data contracts and the ingestion layer.

1. aidj/schemas.py with pydantic models:
   - Section(label: str, start: float, end: float)
   - TempoCandidate(bpm: float, confidence: float)
   - SongProfile: song_id, file_path, file_hash, duration, loudness_lufs, tempo_candidates: list[TempoCandidate], bpm: float | None, beat_times: list[float], downbeat_times: list[float], key: str | None, camelot_code: str | None, key_confidence: float | None, sections: list[Section], phrase_boundaries: list[float], energy_curve: list[float], vocal_activity: list[float], stem_paths: dict[str, str], embedding: list[float] | None, tags: list[str]. All analysis fields optional with defaults so a profile can be built up step by step.
   - MixPlan: from_song, to_song, mix_out_time, mix_in_time, duration_bars, tempo_strategy (enum: match, half_time, double_time, ramp, none), transition_type (enum: blend, bass_swap, echo_out, filter_sweep, stem_swap, cut), automation: dict[str, list[tuple[float, float]]].
   - DeckState: song_id, position, tempo_ratio, gains, active_effects.
   - Provide to_json / from_json helpers.

2. aidj/ingest/loader.py:
   - compute_file_hash(path) using SHA-256 (streamed).
   - load_audio(path, sr=44100, mono=False) -> numpy array + sr, supporting mp3, wav, flac via librosa/soundfile/ffmpeg.
   - measure_loudness(audio, sr) and normalize_loudness(audio, sr, target_lufs) with pyloudnorm.
   - ingest(path) -> returns song_id, decoded normalized audio saved to data/cache/<hash>.wav, and a minimal SongProfile.

3. aidj/store/database.py using Python's built-in sqlite3 module (no extra package):
   - save_profile(profile), get_profile(song_id), get_profile_by_hash(hash), list_songs().
   - Store the full SongProfile as JSON in one column plus indexed columns (song_id, file_hash, bpm, camelot_code).

Acceptance (write tests in tests/test_ingest.py):
- Generate a synthetic 5-second sine/click WAV in the test, ingest it, and confirm the hash is stable, cache file exists, loudness is near target, profile saves and loads identically.
- Ingesting the same file twice returns the same song_id and does not duplicate the database row.
Do NOT implement beat tracking or any other analysis yet.
```

---

## STEP 2: Beat, downbeat and tempo analysis

```
Implement aidj/analyzer/beat_tracker.py.

Requirements:
- Define a BeatBackend protocol: analyze(audio, sr) -> BeatResult(beat_times, downbeat_times, tempo_candidates).
- Install now (only for this step): CPU build of torch (unless there is an NVIDIA GPU) and the Beat This! package. Install nothing else.
- Implement BeatThisBackend as the PRIMARY backend (beats and downbeats from the Beat This! model).
- Implement LibrosaBackend as the FALLBACK (uses only already-installed librosa): librosa beat tracking, estimate downbeats by assuming 4/4 and choosing the beat phase (0-3) with the strongest low-frequency onset energy.
- Import Beat This! lazily; if it is missing or fails, raise a clear BackendUnavailable error and the factory falls back to LibrosaBackend with a logged warning.
- Do NOT implement or install madmom. It is only added later if both backends fail my accuracy check.
- tempo_candidates must contain the main BPM plus half-time and double-time alternatives with confidence scores (for example main 1.0, half and double lower). Normalize the main BPM into a sensible 70-180 range but keep the alternatives.
- Provide get_backend(name="auto") factory and analyze_beats(audio, sr, backend="auto") -> updates fields on a SongProfile (bpm, beat_times, downbeat_times, tempo_candidates).

Acceptance (tests/test_beats.py):
- Generate a synthetic click track at 120 BPM (30 seconds). Detected BPM must be within 2 percent of 120 (or of 60/240 if reported as a candidate), and beat times must be within 50 ms of the true clicks.
- Downbeats must be spaced roughly every 4 beats.
- Fallback to LibrosaBackend works when other backends are not installed.
Add a CLI: `python -m aidj.analyzer.beat_tracker <file>` that prints BPM, candidates and the first 8 downbeats.
Add scripts/check_beats.py <file>: writes a WAV with a click track overlaid on the song (a different, higher click on each downbeat) so I can listen and judge accuracy myself, and prints the BPM and tempo candidates.
```

---

## STEP 3: Key detection and energy curve

```
Implement aidj/analyzer/key_detector.py and aidj/analyzer/energy.py.

key_detector.py:
- Compute chroma features (chroma_cqt or chroma_cens) and estimate the musical key using Krumhansl-Schmuckler (or Temperley) profiles for major and minor.
- Return key name (e.g. "A minor"), key_confidence (0-1), and the Camelot code (e.g. "8A"). Include a complete mapping table for all 24 keys.
- Add helper camelot_distance(code_a, code_b) returning a compatibility score: 1.0 same, 0.8 adjacent number same letter, 0.8 same number other letter, decreasing for farther codes on the wheel (wrap 12 to 1). This is used later as a SOFT score.

energy.py:
- Compute an energy curve: RMS smoothed and resampled to about 1 value per second, normalized to 0-1.
- Also return a simple low-frequency (bass) energy curve.

Update the analysis so results fill SongProfile.key, camelot_code, key_confidence, energy_curve.

Acceptance (tests/test_key_energy.py):
- Synthesize a C major chord (C, E, G sine waves) for 10 seconds; detected key should be C major (8B) or relative A minor (8A) at minimum.
- A synthetic signal that gets louder over time must give a rising energy curve.
- camelot_distance("8A","8A")==1.0 and camelot_distance("12A","1A") is treated as adjacent.
Add scripts/check_key.py <folder> that prints each file's key, Camelot code and confidence so I can compare with a reference. Do NOT install Essentia; use librosa chroma only.
```

---

## STEP 4: Structure and phrase detection

```
Implement aidj/analyzer/structure.py.

Goal: find where phrases and sections start so the mixer can align transitions on phrase boundaries.

Requirements:
- Using the beat and downbeat results, compute phrase_boundaries: downbeat times at multiples of 8 bars (and 16 or 32 when the song's length supports it), starting from the first downbeat.
- Segment the song into sections using a self-similarity approach (librosa recurrence/agglomerative clustering on beat-synchronous features) and the energy curve. Label sections heuristically as intro (first), outro (last), and middle sections as verse, build, drop based on relative energy (low, rising, high). It is fine for labels to be approximate; boundaries must snap to the nearest downbeat.
- Add find_mix_out_candidates(profile) and find_mix_in_candidates(profile) returning phrase-aligned times: mix-out candidates in the last 25 percent of the song (prefer low-energy outro), mix-in candidates near the start (prefer the intro).
- If structure confidence is low, fall back to simple 16-bar blocks from the first downbeat.

Update SongProfile.sections and phrase_boundaries.

Acceptance (tests/test_structure.py):
- On a synthetic track made of 3 distinct 16-bar blocks (different pitch/loudness) at 120 BPM, detect boundaries within one bar of the true ones.
- All returned section boundaries and candidates must be downbeat times from the profile.
```

---

## STEP 5: Stem separation and vocal activity

```
Implement aidj/analyzer/stems.py.

Requirements:
- separate_stems(audio_path_or_array, sr, out_dir) using Demucs (htdemucs) producing vocals, drums, bass, other as WAV files in data/stems/<song_id>/. Use GPU if available (torch.cuda), otherwise CPU, and log which one.
- Cache: if stems already exist for the song_id, skip separation.
- Support separating only a time window (start, end) to save time on CPU, saving to a temporary window folder.
- compute_vocal_activity(vocals_audio, sr) -> list of values (about 1 per 0.5 second) in 0-1 showing vocal presence, plus helper vocals_active_between(profile, t0, t1) -> bool using a threshold.
- Update SongProfile.stem_paths and vocal_activity.
- Provide a CLI: `python -m aidj.analyzer.stems <file>`.
- If demucs is not installed, raise a clear error with install instructions; do not crash import of the package.

Acceptance (tests/test_stems.py):
- Test vocal activity logic with synthetic arrays (silence then a loud tone) without needing Demucs.
- Mark the real Demucs test with @pytest.mark.slow and skip if demucs or the model is unavailable.
```

---

## STEP 6: Embeddings, vector index and the full analysis pipeline

```
Implement aidj/analyzer/embeddings.py, aidj/store/vector_index.py and aidj/pipeline.py.

embeddings.py:
- Define an EmbeddingBackend protocol: embed(audio, sr) -> np.ndarray (unit-normalized).
- Install now (only for this step): transformers (torch is already installed from Step 2). Install nothing else.
- Implement ClapBackend as the ONLY real backend, using Hugging Face transformers (lazy import and lazy model load). Pick a sensible default CLAP checkpoint, resample to the model's required rate, and embed a few 10-second windows from the song (for example start, middle, end) then average.
- Implement a lightweight MfccBackend (librosa only: averaged MFCC + chroma statistics) used only for tests and machines without the CLAP model.
- Do NOT implement MertBackend. It is only added later if CLAP's nearest-neighbour check fails.

vector_index.py:
- A simple NumPy vector index (brute-force cosine similarity on normalized vectors) with add(song_id, vector), search(vector, k, exclude_ids), save/load to data/ (for example as .npy plus a JSON id list). Do NOT install FAISS; brute force is enough for thousands of songs. Keep the same interface so FAISS can be swapped in later.

pipeline.py:
- analyze_song(path, force=False) -> SongProfile that: ingests, checks cache (return cached profile unless force), runs beat/downbeat, key, energy, structure, stems (optional flag), vocal activity, embedding; saves profile to the database and embedding to the index.
- Make each stage optional via flags and robust: if one stage fails, log it and continue with the rest.
- analyze_folder(folder) with a progress log.
- CLI: `python -m aidj.pipeline analyze <file_or_folder> [--no-stems]`.

Acceptance (tests/test_pipeline.py):
- Run the full pipeline (stems disabled, fallback embeddings) on 3 synthetic songs; profiles exist in the database, embeddings are in the index, and a similarity search returns neighbors.
- Running analyze_song twice does not recompute (assert via a counter or log).
Add scripts/check_embeddings.py <folder>: analyzes the songs and prints, for each song, its 3 nearest neighbours with similarity scores, so I can judge by eye whether the "vibe" grouping makes sense (for example Haryanvi songs near each other).
```

---

## STEP 6B: Diagnostics and two small experiments (before the mixer)

```
Add diagnostics and two small experiments. Install nothing new.

1. scripts/report_analysis.py <folder>: for each analyzed song print one table row with: title, duration, BPM to 2 decimals, the top 3 tempo candidates with confidence, number of beats, key, Camelot code, key_confidence, and the time each stage took (ingest, beats, key, energy, structure, embedding, stems if present). Also save the table to data/output/analysis_report.csv.
2. Add a --no-stems timing mode to `python -m aidj.pipeline analyze` that prints the total "fast tier" time per song (everything except stems).
3. Key experiment: add an option in key_detector to compute the chroma from the bass + other stems (summed) instead of the full mix when stems exist. Add scripts/compare_key.py <folder> that prints key, Camelot code and confidence for full-mix vs bass+other for each song. Do NOT change the default.
4. Embedding experiment: add an option to mean-center the embeddings (subtract the library's mean vector, then re-normalize) before the cosine search. Update scripts/check_embeddings.py to print each song's nearest neighbours both ways (raw and mean-centered), plus the minimum and maximum score of each version, so I can see whether the scores spread out more. Do NOT change the default.
5. Add a setting for the number of CPU threads used by Demucs stem separation (default 2 of 4 cores) so the PC stays responsive. Make stem separation runnable as a separate low-priority process.

Acceptance: the report CSV is produced for the analyzed songs, the two experiment scripts run without errors, existing tests still pass.
```

---

## STEP 6C (DONE): Beat grid refinement and diagnostics

Result summary (7 real Haryanvi and Bollywood-style songs): grid_bpm, grid_offset, grid_residual_ms and tempo_stable were added, plus beat diagnostics in `data/output/analysis_report.csv`. Real findings: BPM rounding is fixed by the fitted grid (SOLID BODY 126.988, Fortuner 138.050, Gori Nache 138.007, UDI UDI 126.010, 52 GAJ 110.030, Hero Honda 120.000, Tu Cheez Lajwaab 125.000). The tracker adds doubled beats and loses the beat in intros, breakdowns, fills and endings (52 GAJ, Gori Nache), and endings drift (Tu Cheez up to 140 ms on the last beat). Snapping beats to onsets was tested and left off (median move 7 ms, grid tempo changed 0.07 BPM).

---

## STEP 6D: Make the beat grid trustworthy and tell the mixer where it can be used

```
Install nothing new.

Background (real results on 7 songs): the tracker adds doubled beats and loses the beat mostly in intros, breakdowns, fills and endings; tempo_stable is False for 5 of 7 songs even when the typical error is small; and re-running Beat This! in the listening script gave 352 beats on 52 GAJ while the stored analysis has 375, so the two code paths do not give the same result.

1. Reproducibility. Find why the check script and the stored pipeline analysis disagree. Run Beat This! on the same song three ways: the original decoded file, the loudness-normalized cached WAV, and a mono downmix; run each twice. Print, for each of the 7 songs, beat count, number of doubled beats, number of gaps, and grid_bpm for every variant, in one table. Report whether repeated runs of the same input are identical. Then make the pipeline and every check script use ONE shared function and the same input, and make the check scripts read the stored results by default (recompute only with a --recompute flag). Do NOT change the pipeline's default input until I have seen the table.
2. Explain tempo_stable. For each song print which criterion made it False (for example Hero Honda and UDI UDI have small typical errors but are False). Split it into whole_song_stable and a per-region reliability map.
3. Reliable regions. For each 8-bar phrase (or each 8-second window if phrases are unavailable) set grid_reliable=True when the detected beats stay within 20 ms of the fitted grid with no doubled or missing beats. Store grid_reliable_regions (list of start and end times) in SongProfile and print them per song.
4. Cue points. Change find_mix_in_candidates and find_mix_out_candidates so they return only phrase boundaries inside grid_reliable_regions: for mix-out, at least 2 phrases before the final beat (endings drift); for mix-in, after the intro when the intro is unreliable. If no reliable phrase exists, return fallback candidates with beatmatch_ok=False.
5. Listening experiment (flag, off by default): extrapolate the fitted grid over the whole song, assuming a constant tempo, and write a click file so I can hear whether the doubled beats and the end drift are tracker errors or real tempo changes.

Acceptance: the comparison table and the reliable-regions print-out exist for all 7 songs; the pipeline and the check scripts give identical beat counts on the same input; all existing tests pass; new tests cover the reliability map and the cue-point filter using synthetic beat lists with doubled beats, gaps and an end drift.
```

---

## STEP 7: Offline audio engine (tempo match, alignment, bass swap)

```
Implement the offline audio engine so we can hear transitions as rendered files before building anything live.

Files: aidj/engine/time_stretch.py, deck.py, mixer.py, offline_render.py

time_stretch.py:
- stretch_to_tempo(audio, sr, from_bpm, to_bpm) using pyrubberband (fall back to librosa.effects.time_stretch with a warning if rubberband is missing). Support tempo ratio limits (warn above plus or minus 12 percent) and half/double-time handling by choosing the ratio closest to 1.0 among candidates.
- Return the new audio plus a function mapping original times to stretched times, so beat and downbeat times can be remapped.

mixer.py:
- Equal-power crossfade curves and linear fades.
- 3-band EQ using scipy Butterworth filters (low below 200 Hz, mid, high), and high-pass / low-pass filter helpers.
- apply_bass_swap(a, b, overlap_start, overlap_end, sr): B enters with lows cut, lows are swapped between A and B at the midpoint of the overlap.
- Echo-out and filter-sweep transitions as simple effects written with NumPy and SciPy only. Do NOT install pedalboard.
- Install now (only for this step): pyrubberband (and tell me how to install the rubberband tool if it is missing).
- Stem-aware mixing: if stems exist, allow per-stem gain automation (for example mute B vocals until A vocals end).
- Stems are OPTIONAL. Every transition type must also work without stems, using full-mix filters (bass swap with low-cut and high-pass on the full mixes, echo-out, filter sweep). Use stems or instrumental.wav only if they already exist for that song. Never wait for stem separation.

deck.py:
- Deck class holding the audio (or stems), the profile, current position, tempo ratio.

offline_render.py:
- render_transition(profile_a, profile_b, mix_plan, audio_a, audio_b) -> audio of the transition region, aligning B's mix_in downbeat to A's mix_out downbeat after tempo matching.
- render_mix(list_of_song_ids, plans) -> full mixed audio file in data/output/mix.wav.
- Use hard-coded, manually created MixPlans for now (the decision engine comes in the next step).

Beat grid rules (important, from my real-song results):
- Never use SongProfile.bpm (the rounded display value) for tempo matching. Use grid_bpm and grid_offset where the grid is reliable, and the local tempo measured from the refined grid inside the transition window otherwise.
- Only beat-match inside grid_reliable_regions. If either song's chosen window is not reliable (beatmatch_ok=False), do a non-beatmatched transition (echo_out, filter_sweep, or a cut on a bar line) and log why.
- The tempo ratio is grid_bpm of the incoming song divided by grid_bpm of the outgoing song (or the half-time/double-time equivalent). The 12 percent warning still applies.
- Drift test: after rendering a 32-bar overlap, the beats of both songs must still be within 10 ms of each other at the end of the overlap (measure on the rendered output).
- For every transition the renderer prints the two grid BPMs, the ratio, the mix-out and mix-in times, and whether each window was reliable.

Acceptance (tests/test_engine.py):
- Two synthetic click tracks at 120 and 126 BPM: after rendering a 16-bar blend the beat positions of B (remapped) must line up with A's within 10 ms (verify with onset detection on the output).
- The output has no clipping (peak below 1.0) and no NaNs.
- Bass-swap test: low-band energy of the overlap should never exceed a safe level relative to a single song (no doubled bass).
Also add scripts/demo_transition.py that takes two real files and writes a transition WAV for listening. It should print the tempo ratio used and warn when it exceeds 12 percent.
Test with these real pairs, in this order, using grid_bpm: (1) SOLID BODY (126.988) into UDI UDI (126.010), under 1 percent apart and the same key, the easiest case; (2) Hero Honda (120.000) into SOLID BODY (126.988), about 5.8 percent; (3) Fortuner (138.050) into Gori Nache (138.007), same tempo but different keys, and Gori Nache's first reliable region only starts after its intro; (4) 52 GAJ (110.030) into SOLID BODY (126.988), about 15.4 percent, tests the 12 percent warning and the stretch quality. 52 GAJ should be the outgoing song, because its intro is not reliable. Write each result to data/output/ so I can listen.
```

---

## STEP 8: Decision Engine v0 (rules) and automatic playlist mixing

```
Implement the pluggable Decision Engine and connect it to the offline renderer.

decision/interface.py:
- class DecisionEngine(Protocol) with:
  choose_next(current: SongProfile, position: float, candidates: list[SongProfile], context: dict) -> MixPlan
- Keep this interface stable. It must depend only on aidj.schemas.

decision/rules_v0.py (baseline, all SOFT scores):
- tempo_score: best score across tempo candidates (including half and double time) and the ratio limit; 1.0 when equal, decreasing with the percentage difference.
- key_score: use camelot_distance, multiplied by the song's key_confidence; ignore the key entirely when its confidence is below 0.25 (key detection is weak on Haryanvi tracks).
- vibe_score: cosine similarity of embeddings, normalized relative to the other candidates (min-max or rank), because CLAP scores sit in a narrow band (about 0.6 to 0.95) and absolute values are not meaningful.
- energy_score: prefer small energy steps, with the option of a gentle upward trend.
- If a song has no stems or vocal_activity yet (stems pending), the engine must still return a valid plan: skip stem_swap, prefer bass_swap, echo_out or filter_sweep, and mark the plan with stems_pending=True. Never wait for stems. Only consider candidate songs whose status is ready_fast or ready_full. Prefer candidates whose mix-in window is grid-reliable (beatmatch_ok=True); lower the score instead of excluding the others, and for those choose a non-beatmatched transition type.
- Combined score = weighted sum (weights in config). Return the best candidate and explain the score breakdown in a dict.
- Transition planning: pick mix_out from find_mix_out_candidates and mix_in from find_mix_in_candidates, duration 16 bars (8 when songs are very different), choose transition_type: bass_swap when tempo and key scores are high; echo_out or filter_sweep when they are low; stem_swap when A has vocals in the outro and B has vocals in the intro (delay B vocals until A vocals end). Never overlap vocals of both songs.
- Return a full MixPlan including automation.

decision/learned_v1.py: only a stub class with a docstring and NotImplementedError.

Playlist builder:
- aidj/pipeline.py: auto_mix(folder_or_ids, engine=RulesV0()) -> chooses the order using the engine step by step and renders the full mix with offline_render.render_mix.
- CLI: `python -m aidj.pipeline mix <folder> --out data/output/mix.wav`.

Acceptance (tests/test_decision.py):
- With 3 synthetic profiles, the engine picks the one with closest tempo/key/vibe, and the score breakdown is returned.
- A cross-genre case (95 BPM vs 190 BPM) must produce tempo_strategy half_time or double_time, not a rejection.
- Vocal clash rule: given vocal activity overlap, the plan must delay B's vocals or choose stem_swap.
- Run end to end on a folder of 5 songs and produce a WAV with no errors.
```

---

## STEP 9: Live playback loop with look-ahead

```
Implement the real-time playback loop.

Files: aidj/engine/scheduler.py, aidj/live/runner.py

Requirements:
- Install now (only for this step): sounddevice.
- Use the two analysis tiers: for a song that is not analyzed yet, run the pipeline with stems disabled (fast tier) so it becomes mixable quickly. Run stem separation in a separate low-priority background process limited to 2 threads. Default policy: queue the FULL song's stems, with the song most likely to play next at the front of the queue, and save the results permanently. Use window-only separation (about the last 60 seconds of the current song and the first 60 seconds of the next) only as an emergency shortcut when a chosen pair's stems are not ready in time. If stems are not ready before the mix, use the filter-only transition. Never let Demucs steal enough CPU to make playback glitch.
- Log how long each preparation stage takes so I can see how much look-ahead is needed on this CPU-only PC.
- Song readiness states, stored in the database (add a status column to the songs table): queued, analyzing, ready_fast (fast tier done, mixable with filter-only transitions), ready_full (stems done too), failed. The Decision Engine may only pick songs that are ready_fast or ready_full. A song added during playback is queued and ignored by the DJ until it reaches ready_fast; playback of the current songs must never pause or glitch while it is being processed. States must survive a restart (on startup, resume unfinished work). Never analyze the same file twice (use the file fingerprint). If no other ready song exists, keep the current song playing and fall back gracefully (finish the song, or loop the queue). The state endpoint and UI must show each song's state.
- A LivePlayer that uses sounddevice with an output stream and a callback. The callback only reads from a pre-rendered ring buffer (no disk, no model inference, no heavy allocation inside the callback).
- A background worker thread that stays ahead of playback:
  1. While song A plays, call the DecisionEngine for the next MixPlan.
  2. Make sure the next song is analyzed (use pipeline.analyze_song, run in a worker thread or process).
  3. Pre-render the transition audio (tempo-matched, aligned, with EQ/fades) and queue it into the buffer before the mix-out point.
- Fallback: if analysis or rendering of the next song is not ready by a safe margin before the mix-out time, do a simple fade-out/fade-in to the next already-analyzed song (or just let the current song finish). Log the fallback.
- Keep a small queue of already-analyzed songs as a buffer; support add_to_queue(path), skip(), and get_state() -> DeckState plus upcoming transition info.
- Provide CLI: `python -m aidj.live.runner <folder>` that starts playing and prints status.
- Make the audio output device configurable; add a "null output" mode (renders in real time speed to a WAV) for tests and machines without audio.

Acceptance (tests/test_live.py):
- Using null output, play a queue of 3 short synthetic songs; verify the output has no gaps (no run of exact zeros longer than a threshold between songs) and the transitions happen at the planned times.
- Simulate slow analysis (sleep) and confirm the fallback is used and playback continues.
```

---

## STEP 10: API, WebSocket and basic UI

```
Implement the control API and a simple web UI.

Install now (only for this step): fastapi and uvicorn.

api/server.py (FastAPI):
- POST /songs (add song path or upload), GET /songs, POST /play, POST /skip, POST /queue, POST /mood (energy preference 0 to 1 passed into the Decision Engine context), GET /state.
- WebSocket /ws that broadcasts DeckState, the upcoming MixPlan summary and the playback position about 4 times per second.
- Pydantic request and response models from aidj/schemas.py.

ui/ (plain HTML + JS first, no build step):
- Page showing: current song with waveform (wavesurfer.js from CDN is fine), progress, upcoming song and transition type, queue list, buttons for play, skip, add song, and an energy slider.
- Connects to the WebSocket and updates live.

Also add `python -m aidj.api.server` to launch the app together with the LivePlayer.

Acceptance:
- Tests with FastAPI TestClient for each endpoint and a WebSocket connection test.
- Manual check: start the server, open the page, add 3 songs, hear the mix, and see the state update.
```

---

## STEP 11: Feedback logging and learning scaffold (prepare for ML)

```
Prepare for the learned decision engine without training anything yet.

1. Feedback logging: add a table `transition_log` (from_song, to_song, mix_plan JSON, timestamp, skipped_early bool, liked bool/NULL, manual_override bool). Log every transition automatically; add API endpoints POST /feedback/like and /feedback/dislike for the latest transition.
2. training/dataset.py: build a pair-features dataset from the log: tempo ratio, key distance, embedding cosine similarity, energy delta, vocal overlap flag, transition type, label (liked / not skipped).
3. training/train_scorer.py: install scikit-learn and joblib now (only for this step). Train a small scikit-learn model (for example gradient boosting or logistic regression) that predicts transition quality from the pair features; save with joblib; evaluate with a train/test split. Do NOT install LightGBM or MLflow.
4. decision/learned_v1.py: implement LearnedV1Engine that wraps RulesV0, but re-ranks the candidates using the trained scorer (falls back to RulesV0 if no model exists).
5. scripts/compare_engines.py: render the same song set with RulesV0 and LearnedV1 for A/B listening.

Acceptance:
- Unit tests on dataset building with a synthetic log.
- Training runs on a synthetic dataset and the engine loads and uses the model.
- With no model file, LearnedV1Engine behaves exactly like RulesV0.
```

---

## After the steps: what comes next

- Test on real music (including Haryanvi to English and other cross-genre pairs) and tune the rule weights by listening.
- Collect real feedback and DJ-set data to train the learned engine properly.
- Optional: add a text-only LLM advisor for transition suggestions (background, with fallback) and natural-language controls.
- Replace the Python audio engine with a C++ JUCE core behind the same interfaces (Step 7 and Step 9 are the parts that will be replaced).

## Tips for working with Cursor

- Start each step in a **fresh chat** and mention `@CURSOR_BUILD_PLAN.md` and the architecture document for context.
- Ask Cursor to run the tests itself and fix failures before saying the step is done.
- Commit to git after every passing step so you can roll back.
- Use short real songs (30 to 60 seconds) while developing, because Demucs and embeddings are slow on CPU.
- If a library fails to install, do not fight it. Tell Cursor to stop and report, then use the next option from the table in Part A.
- Check the checkpoints in Part A (beats, key, embeddings, transitions) with your own songs before moving past those steps.
