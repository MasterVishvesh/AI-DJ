# UI now and next

Target look: the latest dark navy/purple **AI LIVE DJ** mockup — full-width Now/Up next + controls, Queue with Last Mix / System Health beside it only, green progress over light waveform, rectangular transport, `#` queue column, color-coded tags.

Page: `http://127.0.0.1:8010`  
File: `ui/index.html`  
Living project plan: `docs/PLAN.md`

---

## What we have now (mockup layout)

### Top bar
- Brand **AI LIVE DJ**
- Round badge
- Blend mode select: Simple blends / Classic moves
- Player connected status
- Default audio device label
- Help / Settings

### Hero
- **Now playing** card with art placeholder, title, status badge, scrubbable progress (±10/±20s + drag), waveform strip
- **Up next** card with mix length and move badge

### Controls
- **Start / Pause / Continue** (one button, label changes), Skip, Stop, Mute, Loop
- Stop no longer kills the set — Continue resumes
- Seek: progress drag + ±10s / ±20s (`POST /seek`); near the exit, hands off to the normal mix / Skip path
- Join length: **10-15s** / **By move**
- Set energy slider
- Each launch uses a **random planner seed** (unless `--seed N`) so the opener and chain change

### Queue
- Track count
- Search
- Filters: All / Ready / Analyzing / Failed
- **+ Add Tracks** (browse upload)
- **Add Songs** (system file dialog, songs from any folder join the queue)
- **Load Playlist** (system folder or playlist-file dialog, replaces the queue)
- Rows: handle, mini art, title, duration, status pill, **Play Next**, remove

### Sidebar
- **Chat**: full chat view from the top bar, with a choice of Auto, Always model, or Quick commands only. Chat can read run logs, stored songs, ratings, and project files. It cannot edit code, and actions the model proposes wait for Confirm
- **Last mix**: star rating, tags, note box, Save Rating
- **System health**: look-ahead, CPU, stems, last join, set seed, buffer / underflow note

### Footer
- Playlist path
- Stems mode select
- Live updates connected

---

## Still missing vs the mockup

1. Real photo album art from the file (we generate neon city covers per song)
2. Previous-track button (disabled; player has skip-forward only)
3. Live device switching without restart (dropdown lists devices; restart still required to apply)
4. Drag-to-reorder queue
5. True analysis percent from the backend (UI shows a stable estimated percent)
6. Full Settings / Help panels beyond toasts

---

## Suggested next builds

1. Drag-reorder queue + Play later
2. Device picker wired to sounddevice
3. Cover art from file tags or a generated vibe image
