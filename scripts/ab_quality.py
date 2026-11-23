"""The same eight joins under the old defaults and the safe defaults.

Old: fixed 10 to 15 seconds, both songs meet in the middle.
New: by_move, the outgoing song keeps its tempo.
"""

from __future__ import annotations

import sys
from pathlib import Path

from aidj.config import settings
from aidj.decision.rules_v0 import _ready
from aidj.store.database import list_songs

_CASES = (
    ("old", "fixed_10_15", "meet_middle"),
    ("new", "by_move", "a_master"),
)


def main() -> int:
    """Write both defaults and a position map."""
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.ab_join_policy import _map, _plays, _render, _song_order

    library = [song for song in list_songs() if _ready(song)]
    order = _song_order(library)
    if len(order) < 2:
        print("not enough ready songs")
        return 1
    folder = settings.data_dir / "output" / "ab_quality"
    folder.mkdir(parents=True, exist_ok=True)
    by_id = {song.song_id: song for song in library}
    lines: list[str] = []
    for label, policy, tempo in _CASES:
        plays = _plays(library, order, policy, tempo)
        lines.append(f"{label}  {policy}  {tempo}")
        for index in range(min(8, len(plays) - 1)):
            outgoing = plays[index]
            incoming = plays[index + 1]
            name = f"{label}-{index + 1:02d}.wav"
            pre, overlap, post = _render(
                by_id[outgoing.song_id],
                by_id[incoming.song_id],
                outgoing,
                incoming,
                folder / name,
            )
            lines.append(
                _map(
                    by_id[outgoing.song_id],
                    by_id[incoming.song_id],
                    outgoing,
                    incoming,
                    name,
                    pre,
                    overlap,
                    post,
                )
            )
            print(
                f"{name}  {incoming.move}  {incoming.transition_seconds:.2f}s  "
                f"out {incoming.stretch_outgoing * 100:+.2f}%  "
                f"in {incoming.stretch_incoming * 100:+.2f}%"
            )
        lines.append("")
    (folder / "position_map.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {folder / 'position_map.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
