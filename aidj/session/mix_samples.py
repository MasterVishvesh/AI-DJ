"""Short listening clips for the mixes the logs recorded."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import soundfile

from aidj.config import project_root, settings
from aidj.engine.mixer import ducked_blend
from aidj.engine.moves import render_prepared_move
from aidj.schemas import TransitionType
from aidj.session.render import load_song_audio
from aidj.store.database import get_profile

logger = logging.getLogger(__name__)

_LEAD_SECONDS = 6.0
_TAIL_SECONDS = 4.0


def sample_dir() -> Path:
    """Where the listening clips are stored."""
    folder = project_root() / "data" / "output" / "mix-samples"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def list_samples() -> list[dict[str, str]]:
    """The clips that are ready to play, with the songs they use."""
    index = sample_dir() / "index.json"
    if not index.is_file():
        return []
    rows = json.loads(index.read_text(encoding="utf-8"))
    ready = []
    for row in rows:
        path = sample_dir() / str(row.get("file", ""))
        if path.is_file():
            ready.append(
                {key: str(row.get(key, "")) for key in ("id", "title", "songs", "note", "file")}
            )
    return ready


def build_samples() -> list[dict[str, str]]:
    """Render one clip for each mix the logs used, plus the unused buildup drop."""
    picks = _pick_joins()
    rows: list[dict[str, str]] = []
    for sample_id, title, note, dossier, kind in picks:
        clip = _render(dossier, kind)
        if clip is None:
            logger.warning("could not render %s", sample_id)
            continue
        path = sample_dir() / f"{sample_id}.wav"
        soundfile.write(path, clip.T, settings.sample_rate)
        rows.append(
            {
                "id": sample_id,
                "title": title,
                "songs": f"{_short(dossier.get('title_a'))} → {_short(dossier.get('title_b'))}",
                "note": note,
                "file": path.name,
            }
        )
        logger.info("wrote mix sample %s", path.name)
    index = sample_dir() / "index.json"
    index.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def _pick_joins() -> list[tuple[str, str, str, dict, str]]:
    """One logged join for each mix, preferring a join whose songs still exist."""
    wanted = [
        (
            "simple-close",
            "Simple beat-matched overlap",
            "What the live DJ plays when the tempos are close.",
            "simple",
        ),
        (
            "simple-far",
            "Simple far-tempo overlap",
            "What the live DJ plays when the tempos are more than 8% apart.",
            "simple",
        ),
        (
            "classic-lowcut",
            "Classic bass swap",
            "The classic low-cut layer and bass swap.",
            "lowcut_layer_bass_swap",
        ),
        (
            "classic-crossfade",
            "Classic long crossfade",
            "The classic long crossfade.",
            "long_crossfade",
        ),
        (
            "echo-cut",
            "Echo cut drop",
            "The old song echoes out and the new song drops in.",
            "echo_cut_drop",
        ),
        (
            "filter-sweep",
            "Filter sweep drop",
            "A filter opens into the new song.",
            "filter_sweep_bass_kill_drop",
        ),
        (
            "buildup",
            "Buildup drop",
            "This move is in the engine. The logs never used it.",
            "buildup_drop",
        ),
    ]
    found: dict[str, dict] = {}
    logs = project_root() / "data" / "logs"
    for folder in sorted(logs.iterdir()):
        joins = folder / "joins"
        if not joins.is_dir():
            continue
        for path in sorted(joins.glob("j*.json")):
            dossier = json.loads(path.read_text(encoding="utf-8"))
            if not _songs_ready(dossier):
                continue
            reason = str(dossier.get("move_reason") or "")
            move = str(dossier.get("move") or "")
            if reason.startswith("beat-matched blend"):
                found["simple-close"] = dossier
            elif reason.startswith("tempos are far apart"):
                found["simple-far"] = dossier
            elif move == "lowcut_layer_bass_swap":
                found["classic-lowcut"] = dossier
            elif move == "long_crossfade":
                found["classic-crossfade"] = dossier
            elif move in {"echo_cut_drop", "filter_sweep_bass_kill_drop"}:
                found[move] = dossier
    fallback = found.get("simple-close") or found.get("classic-lowcut")
    rows = []
    for sample_id, title, note, kind in wanted:
        dossier = found.get(sample_id) or found.get(kind) or fallback
        if sample_id == "buildup":
            dossier = fallback
        if dossier is None:
            continue
        rows.append((sample_id, title, note, dossier, kind))
    return rows


def _songs_ready(dossier: dict) -> bool:
    """True when both song files are still on disk."""
    for key in ("song_id_a", "song_id_b"):
        profile = get_profile(str(dossier.get(key, "")))
        if profile is None or not Path(profile.file_path).is_file():
            return False
    return True


def _render(dossier: dict, kind: str) -> np.ndarray | None:
    """A short clip: the outgoing song, the overlap, then the incoming song."""
    outgoing = get_profile(str(dossier.get("song_id_a", "")))
    incoming = get_profile(str(dossier.get("song_id_b", "")))
    if outgoing is None or incoming is None:
        return None
    rate = settings.sample_rate
    left = _channels(load_song_audio(outgoing, rate))
    right = _channels(load_song_audio(incoming, rate))
    side_a = dossier.get("a") or {}
    side_b = dossier.get("b") or {}
    exit_at = float(side_a.get("file_end") or side_a.get("file_start") or 30.0)
    entry = float(side_b.get("file_start") or 0.0)
    overlap = max(2.0, float(dossier.get("length_seconds") or 8.0))
    lead = _slice(left, exit_at - overlap - _LEAD_SECONDS, exit_at - overlap, rate)
    out_mix = _slice(left, exit_at - overlap, exit_at, rate)
    in_mix = _slice(right, entry, entry + overlap, rate)
    tail = _slice(right, entry + overlap, entry + overlap + _TAIL_SECONDS, rate)
    mixed = _mix(kind, out_mix, in_mix, rate, float(outgoing.grid_bpm or outgoing.bpm or 120.0))
    return np.concatenate([lead, mixed, tail], axis=1)


def _mix(
    kind: str,
    outgoing: np.ndarray,
    incoming: np.ndarray,
    rate: int,
    bpm: float,
) -> np.ndarray:
    """Render one overlap. Simple joins use the plain fade the live player uses."""
    if kind == "simple":
        return ducked_blend(outgoing, incoming, rate)
    move = {
        "lowcut_layer_bass_swap": TransitionType.lowcut_layer_bass_swap,
        "long_crossfade": TransitionType.long_crossfade,
        "echo_cut_drop": TransitionType.echo_cut_drop,
        "filter_sweep_bass_kill_drop": TransitionType.filter_sweep_bass_kill_drop,
        "buildup_drop": TransitionType.buildup_drop,
    }[kind]
    return render_prepared_move(move, outgoing, incoming, rate, bpm=bpm).audio


def _channels(audio: np.ndarray) -> np.ndarray:
    """Channel-first stereo."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return np.stack([array, array])
    if array.shape[0] > array.shape[1]:
        return array.T
    return array


def _slice(audio: np.ndarray, start: float, end: float, rate: int) -> np.ndarray:
    """Audio between two file times, padded with silence when the window runs past the file."""
    first = max(0, int(round(start * rate)))
    last = max(first + 1, int(round(end * rate)))
    piece = audio[:, first:last]
    need = last - first
    if piece.shape[1] < need:
        piece = np.pad(piece, ((0, 0), (0, need - piece.shape[1])))
    return piece


def _short(title: object) -> str:
    """A song title without the file ending."""
    name = Path(str(title or "")).name
    return name.rsplit(".", 1)[0][:48]
