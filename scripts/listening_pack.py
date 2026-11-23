"""Re-render the ten Step 8B joins and twelve joins from the live planner.

Each file is 40 seconds before the overlap, the join, and 40 seconds after it.
The twelve new joins are taken from one seeded plan, in that plan's order,
preferring a join the first time its move appears. They are not chosen by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

from aidj.config import settings
from aidj.decision.rules_v0 import RulesV0, _ready
from aidj.schemas import Play, SongProfile
from aidj.session.planner import SetPlanner
from aidj.store.database import list_songs

_SEED = 8
_CONTEXT_JOINS = 12
_PLAN_PLAYS = 40

# The ten files from data/output/moves_8b.txt, in that order.
_EIGHT_B: tuple[tuple[str, str, str], ...] = (
    ("song5 SOLID BODY.mp3", "song6 UDI UDI.mp3", "01_solid_into_udi"),
    ("song3 Hero Honda.mp3", "song5 SOLID BODY.mp3", "02_hero_into_solid"),
    ("song2 Fortuner.mp3", "song7 Gori Nache.mp3", "03_fortuner_into_gori"),
    ("song1 52 GAJ.mp3", "song5 SOLID BODY.mp3", "04_52gaj_into_solid"),
    ("song2 Fortuner.mp3", "song3 Hero Honda.mp3", "05_fortuner_into_hero"),
    ("song5 SOLID BODY.mp3", "song4 Abhi Toh Party.mp3", "06_solid_into_abhi"),
    (
        "Lambi Lambi Chhori ： Pardeep Boora ｜ Pooja Hooda ｜ Ashoka Deswal ｜ "
        "Parul Khatri ｜ Haryanvi Song.mp3",
        "song4 Tu Cheez Lajwaab.mp3",
        "07_lambi_into_tu_cheez",
    ),
    (
        "song4 Tu Cheez Lajwaab.mp3",
        "Lambi Lambi Chhori ： Pardeep Boora ｜ Pooja Hooda ｜ Ashoka Deswal ｜ "
        "Parul Khatri ｜ Haryanvi Song.mp3",
        "08_tu_cheez_into_lambi",
    ),
    (
        "Left Right (Official Video) Ajay Hooda & Neha Rana ｜｜ S Surila ｜｜ "
        "New Haryanvi Song 2020 ｜ Mor Music.mp3",
        "song1 yoyo.mp3",
        "09_left_right_into_yoyo",
    ),
    (
        "Oh Ho Ho Ho (Remix) Full Video Song ｜ Hindi Medium ｜ Irrfan Khan ｜ "
        "Sukhbir, Ikka.mp3",
        "गोरी नागोरी का मुंबई वायरल डांस ｜ chunni mein chunni mein ｜ "
        "परफ्यूम लगावे चुन्नी में ｜ Gori Nagori.mp3",
        "10_oh_ho_into_gori_nagori",
    ),
)


def main() -> int:
    """Write the pack and one position map."""
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.ab_join_policy import _map, _render
    library = [song for song in list_songs() if _ready(song)]
    by_name = {Path(song.file_path).name: song for song in library}
    folder = settings.data_dir / "output" / "listening_pack"
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["Step 8B pairs, rendered by the live planner", ""]
    for outgoing_name, incoming_name, stem in _EIGHT_B:
        outgoing = by_name.get(outgoing_name)
        incoming = by_name.get(incoming_name)
        if outgoing is None or incoming is None:
            missing = outgoing_name if outgoing is None else incoming_name
            print(f"missing {missing}")
            return 1
        lines.append(_write(library, outgoing, incoming, folder / f"{stem}.wav", _render, _map))
    lines.append("")
    lines.append("Twelve joins from the live planner, seed 8")
    lines.append("")
    plays = _planned(library)
    for index, (outgoing, incoming) in enumerate(_representative(plays), start=11):
        name = f"{index:02d}_{_slug(incoming.move or 'join')}.wav"
        out_song = next(song for song in library if song.song_id == outgoing.song_id)
        in_song = next(song for song in library if song.song_id == incoming.song_id)
        lines.append(
            _write(library, out_song, in_song, folder / name, _render, _map, outgoing, incoming)
        )
    text = "\n".join(lines) + "\n"
    (folder / "position_map.txt").write_text(text, encoding="utf-8")
    print(f"wrote {folder / 'position_map.txt'}")
    return 0


def _write(
    library: list[SongProfile],
    outgoing: SongProfile,
    incoming: SongProfile,
    path: Path,
    render,
    position,
    out_play: Play | None = None,
    in_play: Play | None = None,
) -> str:
    """Render one join. A missing play is planned from this ordered pair."""
    if out_play is None or in_play is None:
        out_play, in_play = _pair(library, outgoing, incoming)
    pre, overlap, post = render(outgoing, incoming, out_play, in_play, path)
    block = position(outgoing, incoming, out_play, in_play, path.name, pre, overlap, post)
    print(block)
    print(f"  wrote {path.name}")
    return block


def _pair(
    library: list[SongProfile],
    outgoing: SongProfile,
    incoming: SongProfile,
) -> tuple[Play, Play]:
    """The live planner's join from ``outgoing`` into ``incoming``."""
    planner = SetPlanner(library, RulesV0(), _SEED)
    first = planner.plan_specific(outgoing)
    second = planner.plan_specific(incoming)
    if first is None or second is None:
        raise RuntimeError(f"could not plan {outgoing.file_path} into {incoming.file_path}")
    return first, second


def _planned(library: list[SongProfile]) -> list[Play]:
    """The opening of one seeded set."""
    planner = SetPlanner(library, RulesV0(), _SEED)
    plays: list[Play] = []
    while len(plays) < _PLAN_PLAYS:
        play = planner.next_play()
        if play is None:
            break
        plays.append(play)
    return plays


def _representative(plays: list[Play]) -> list[tuple[Play, Play]]:
    """Up to twelve joins from ``plays``, the first of each move, then the rest."""
    joins = list(zip(plays, plays[1:], strict=False))
    first: list[tuple[Play, Play]] = []
    seen: set[str] = set()
    for pair in joins:
        move = pair[1].move
        if move not in seen:
            seen.add(move)
            first.append(pair)
    chosen = list(first)
    used = {id(pair[1]) for pair in chosen}
    for pair in joins:
        if len(chosen) >= _CONTEXT_JOINS:
            break
        if id(pair[1]) in used:
            continue
        chosen.append(pair)
        used.add(id(pair[1]))
    chosen.sort(key=lambda pair: plays.index(pair[1]))
    return chosen[:_CONTEXT_JOINS]


def _slug(move: str) -> str:
    """A short file-name piece for a move."""
    return move.replace("_", "-")[:40]


if __name__ == "__main__":
    sys.exit(main())
